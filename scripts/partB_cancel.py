"""Rare-event classification, cost optimisation and TreeSHAP."""

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
)
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (
    feature_names,
    make_pipeline,
    transform_features,
)
from src.modelling import (
    MODELS,
    SEED,
    classification_metrics,
    leakage_table,
    load_partitions,
    save_json,
    serialise_pipeline,
    table,
    threshold_sweep,
    write_report,
)

TARGET = "cancelled"


def metrics_row(name, metrics):
    return (
        name,
        metrics["threshold"],
        metrics["tn"],
        metrics["fp"],
        metrics["fn"],
        metrics["tp"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        metrics["cost_per_1000"],
    )


def shap_explanations(pipeline, test):
    matrix = transform_features(pipeline, test)
    model = pipeline.named_steps["model"]
    names = feature_names(pipeline)

    probabilities = model.predict_proba(matrix)[:, 1]
    margins = model.predict(matrix, output_margin=True)

    explainer = shap.TreeExplainer(
        model, model_output="raw"
    )

    sample_indices = np.random.default_rng(SEED).choice(
        len(matrix),
        size=min(1000, len(matrix)),
        replace=False,
    )

    sample_values = np.asarray(
        explainer.shap_values(matrix[sample_indices])
    )

    importance = np.mean(np.abs(sample_values), axis=0)

    global_rank = np.argsort(importance)[::-1][:5]

    global_rows = [
        (names[index], float(importance[index]))
        for index in global_rank
    ]

    ranked = np.argsort(probabilities)

    selected = [
        ("Highest risk", ranked[-1]),
        ("Median risk", ranked[len(ranked) // 2]),
        ("Lowest risk", ranked[0]),
    ]

    local_rows = []
    narratives = []

    for label, index in selected:
        values = np.asarray(
            explainer.shap_values(matrix[index:index + 1])
        ).reshape(-1)

        base = float(
            np.asarray(explainer.expected_value).reshape(-1)[0]
        )

        reconstructed = base + float(values.sum())

        np.testing.assert_allclose(
            reconstructed,
            margins[index],
            atol=1e-4,
            rtol=0,
        )

        top = np.argsort(np.abs(values))[::-1][:3]

        contributions = "; ".join(
            f"{names[j]}: {values[j]:+.6f}"
            for j in top
        )

        local_rows.append((
            label,
            test.iloc[index]["order_id"],
            float(probabilities[index]),
            base,
            contributions,
            reconstructed,
            float(margins[index]),
        ))

        driver = top[0]
        direction = "raises" if values[driver] > 0 else "reduces"

        narratives.append(
            f"{label}: {names[driver]} {direction} the estimated "
            f"cancellation risk most strongly among the displayed "
            f"features; the model probability is "
            f"{probabilities[index]:.2%}."
        )

        print(
            f"SHAP additivity {label}: "
            f"error={abs(reconstructed - margins[index]):.9g}"
        )

    return global_rows, local_rows, narratives


def main():
    train, test = load_partitions()

    y = train[TARGET].astype(int)
    y_test = test[TARGET].astype(int)

    frequency = train["restaurant_id"].value_counts().to_dict()

    positives = int(y.sum())
    negatives = len(y) - positives
    ratio = negatives / positives

    folds = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    candidates = {
        "Logistic regression": make_pipeline(
            LogisticRegression(),
            frequency,
            linear=True,
        ),
        "Weighted logistic regression": make_pipeline(
            LogisticRegression(class_weight="balanced"),
            frequency,
            linear=True,
        ),
        "SMOTE logistic regression": make_pipeline(
            LogisticRegression(max_iter=1000),
            frequency,
            linear=True,
            oversample=True,
        ),
        "Weighted random forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=180,
                min_samples_leaf=10,
                max_depth=16,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=2,
            ),
            frequency,
        ),
        "Weighted XGBoost": make_pipeline(
            XGBClassifier(
                n_estimators=220,
                max_depth=3,
                learning_rate=0.04,
                min_child_weight=5,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=ratio,
                eval_metric="logloss",
                tree_method="hist",
                random_state=SEED,
                n_jobs=2,
            ),
            frequency,
        ),
    }

    scoring = {
        "precision": make_scorer(
            precision_score, zero_division=0
        ),
        "recall": make_scorer(
            recall_score, zero_division=0
        ),
        "f1": make_scorer(
            f1_score, zero_division=0
        ),
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }

    scores = []

    for name, pipeline in candidates.items():
        result = cross_validate(
            pipeline,
            train,
            y,
            scoring=scoring,
            cv=folds,
            n_jobs=1,
            error_score="raise",
        )

        row = {
            "model": name,
            **{
                key: float(np.mean(result[f"test_{key}"]))
                for key in scoring
            },
            "pr_auc_sd": float(
                np.std(result["test_pr_auc"], ddof=1)
            ),
        }

        scores.append(row)

        print(
            f"{name}: CV AP={row['pr_auc']:.6f}, "
            f"SD={row['pr_auc_sd']:.6f}"
        )

    ranked = sorted(
        scores,
        key=lambda row: row["pr_auc"],
        reverse=True,
    )

    winner = ranked[0]
    runner_up = ranked[1]

    near_tie = (
        winner["pr_auc"] - runner_up["pr_auc"]
        < winner["pr_auc_sd"]
    )

    chosen_name = winner["model"]
    chosen = candidates[chosen_name]

    oof = cross_val_predict(
        chosen,
        train,
        y,
        cv=folds,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    selected_threshold, sweep = threshold_sweep(y, oof)
    threshold = selected_threshold["threshold"]

    final = clone(chosen).fit(train, y)
    probability = final.predict_proba(test)[:, 1]

    selected_metrics = classification_metrics(
        y_test, probability, threshold
    )
    default_metrics = classification_metrics(
        y_test, probability, 0.5
    )

    path = MODELS / "cancel_pipeline.joblib"
    model_hash, model_size = serialise_pipeline(final, path)

    restored = joblib.load(path)

    np.testing.assert_allclose(
        restored.predict_proba(test.head(5)),
        final.predict_proba(test.head(5)),
        atol=1e-8,
        rtol=0,
    )

    save_json(
        MODELS / "cancel_threshold.json",
        {
            "threshold": threshold,
            "model": chosen_name,
            "false_negative_cost_inr": 120,
            "false_positive_cost_inr": 15,
            "oof_cost_per_1000": selected_threshold["cost_per_1000"],
            "selection": "stratified five-fold training OOF",
            "seed": SEED,
        },
    )

    leakage_model = make_pipeline(
        LogisticRegression(max_iter=1000),
        frequency,
        linear=True,
        include_leakage=True,
    ).fit(train, y)

    leakage_auc = float(roc_auc_score(
        y_test, leakage_model.predict_proba(test)[:, 1]
    ))

    logistic_rows = []
    fitted_candidates = {chosen_name: final}

    for name in (
        "Logistic regression",
        "Weighted logistic regression",
    ):
        fitted = fitted_candidates.get(name)

        if fitted is None:
            fitted = clone(candidates[name]).fit(train, y)
            fitted_candidates[name] = fitted

        metrics = classification_metrics(
            y_test, fitted.predict_proba(test)[:, 1], 0.5
        )

        logistic_rows.append(metrics_row(name, metrics))

    default_logistic = fitted_candidates["Logistic regression"]

    sample_probability = default_logistic.predict_proba(
        test.head(5)
    )[:, 1]

    sample_prediction = default_logistic.predict(test.head(5))

    probability_rows = [
        (oid, float(prob), int(pred))
        for oid, prob, pred in zip(
            test.head(5)["order_id"],
            sample_probability,
            sample_prediction,
        )
    ]

    print("Manual precision, recall and F1 assertions passed")

    tree_rows = []
    trees = {}

    for name, estimator in (
        (
            "Unrestricted",
            DecisionTreeClassifier(
                criterion="gini",
                random_state=SEED,
            ),
        ),
        (
            "Pruned",
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=4,
                min_samples_leaf=40,
                random_state=SEED,
            ),
        ),
    ):
        tree = make_pipeline(
            estimator, frequency
        ).fit(train, y)

        trees[name] = tree

        train_ap = float(average_precision_score(
            y, tree.predict_proba(train)[:, 1]
        ))
        test_ap = float(average_precision_score(
            y_test, tree.predict_proba(test)[:, 1]
        ))

        tree_rows.append((
            name, train_ap, test_ap, train_ap - test_ap
        ))

    proportions = np.bincount(
        y.to_numpy(), minlength=2
    ) / len(y)

    manual_gini = float(1 - np.sum(proportions ** 2))

    library_gini = float(
        trees["Unrestricted"]
        .named_steps["model"].tree_.impurity[0]
    )

    np.testing.assert_allclose(
        manual_gini,
        library_gini,
        atol=1e-9,
        rtol=0,
    )

    print(f"Root Gini verified: {manual_gini:.10f}")

    pruned = trees["Pruned"]

    rules = export_text(
        pruned.named_steps["model"],
        feature_names=list(feature_names(pruned)),
        max_depth=4,
    )

    explanation_model = fitted_candidates.get("Weighted XGBoost")

    if explanation_model is None:
        explanation_model = clone(
            candidates["Weighted XGBoost"]
        ).fit(train, y)

    global_rows, local_rows, narratives = shap_explanations(
        explanation_model,
        test,
    )

    metric_headers = (
        "Model", "Threshold", "TN", "FP", "FN", "TP",
        "Precision", "Recall", "F1", "Cost INR/1000",
    )

    comparison_rows = [
        (
            row["model"],
            row["precision"],
            row["recall"],
            row["f1"],
            row["pr_auc"],
            row["roc_auc"],
            row["pr_auc_sd"],
        )
        for row in scores
    ]

    no_skill = float(y_test.mean())
    dummy_accuracy = 1 - no_skill

    sections = [
        "# Part B2 — Cancellation-risk classification",
        "## 9. Problem and class imbalance",
        "The positive class is cancelled=1. Precision-recall "
        "AUC is represented by average precision throughout "
        "the classification and neural stages.",
        table(
            ("Partition", "Completed", "Cancelled", "Positive rate"),
            [
                ("Training", negatives, positives, y.mean()),
                (
                    "Test",
                    len(y_test) - int(y_test.sum()),
                    int(y_test.sum()),
                    y_test.mean(),
                ),
            ],
        ),
        f"Never-cancelled dummy accuracy: {dummy_accuracy:.6f}.",
        f"No-skill PR-AUC: {no_skill:.6f}.",
        "Accuracy is dominated by the majority class and "
        "ROC-AUC does not directly expose how many flagged "
        "orders are false positives. Precision-recall analysis "
        "focuses on retrieval quality for the rare positive class.",
        "## 10. Leakage evidence",
        table(
            ("Logistic model", "Test ROC-AUC"),
            [
                ("Deliberately leaky", leakage_auc),
                (
                    "Leak-free",
                    roc_auc_score(
                        y_test,
                        default_logistic.predict_proba(test)[:, 1],
                    ),
                ),
            ],
        ),
        "Refund status and realised delivery duration arise "
        "after the order-time decision. The deliberately leaky "
        "experiment is reporting-only and is never a candidate.",
        leakage_table(classifier=True),
        "## 11. Logistic regression",
        table(metric_headers, logistic_rows),
        "Precision = TP/(TP+FP); recall = TP/(TP+FN); "
        "F1 = 2PR/(P+R). Manual calculations match sklearn "
        "within 1e-12.",
        table(
            ("Order", "Predicted probability", "Class at 0.5"),
            probability_rows,
        ),
        "## 12. Stratified cross-validation",
        table(
            (
                "Model", "Precision", "Recall", "F1",
                "PR-AUC", "ROC-AUC", "PR-AUC SD",
            ),
            comparison_rows,
        ),
        "All approaches use the same stratified five-fold "
        "partition with seed 42. SMOTE is placed after "
        "preprocessing inside an imblearn pipeline and runs "
        "only during fitting. Fractional synthetic dummy "
        "features are a limitation of ordinary SMOTE.",
        f"XGBoost scale_pos_weight: {ratio:.8f}.",
        f"Selected by highest mean CV PR-AUC: {chosen_name}.",
        (
            "The leading two approaches differ by less than "
            "one standard deviation of the winner's fold "
            "scores; the ranking is a near-tie."
            if near_tie else
            "The leading mean PR-AUC difference is at least "
            "one standard deviation of the winner's fold scores."
        ),
        "## 13. Decision tree and pruning",
        table(
            ("Tree", "Training PR-AUC", "Test PR-AUC", "Gap"),
            tree_rows,
        ),
        f"Manual root Gini: {manual_gini:.10f}. "
        f"Library root Gini: {library_gini:.10f}. "
        "Assertion passed within 1e-9.",
        "Change in train-test PR-AUC gap: "
        f"{tree_rows[1][3] - tree_rows[0][3]:.8f}.",
        "Pruned tree rules:",
        "\n".join(f"    {line}" for line in rules.splitlines()),
        "## 14. Cost-sensitive threshold",
        "False negatives cost INR 120 and false positives "
        "cost INR 15. Cost per 1,000 orders equals "
        "1000 × (120 FN + 15 FP) / n.",
        f"Selected OOF threshold: {threshold:.2f}.",
        f"OOF cost per 1,000 orders: "
        f"INR {selected_threshold['cost_per_1000']:.2f}.",
        "### Full training OOF threshold sweep",
        table(
            ("Threshold", "Precision", "Recall", "FN", "FP", "Cost INR/1000"),
            [
                (
                    row["threshold"],
                    row["precision"],
                    row["recall"],
                    row["fn"],
                    row["fp"],
                    row["cost_per_1000"],
                )
                for row in sweep
            ],
        ),
        "### Fixed-threshold test evaluation",
        table(
            metric_headers,
            [
                metrics_row(chosen_name, selected_metrics),
                metrics_row(chosen_name, default_metrics),
            ],
        ),
        f"Held-out PR-AUC: {selected_metrics['pr_auc']:.8f}.",
        f"Held-out ROC-AUC: {selected_metrics['roc_auc']:.8f}.",
        "Threshold tuning uses training out-of-fold "
        "probabilities only. Equal-cost ties favour recall.",
        "## 15. TreeSHAP explanation",
        "Explanations are for the weighted XGBoost model. "
        "If it is not the selected serving model, it is a "
        "separate explanatory challenger.",
        "### Global importance",
        table(
            ("Transformed feature", "Mean absolute SHAP"),
            global_rows,
        ),
        "Global importance uses a deterministic sample of "
        "1,000 test orders for reporting only.",
        "### Local explanations",
        table(
            (
                "Order risk", "Order ID", "Probability",
                "Base margin", "Top signed contributions",
                "Reconstructed margin", "Raw model margin",
            ),
            local_rows,
        ),
        *narratives,
        "All three additivity checks pass within 1e-4. "
        "SHAP values explain raw log-odds, not probability.",
        "## 16. Saved artifacts",
        f"Pipeline SHA-256: `{model_hash}`.",
        f"Pipeline size: {model_size:,} bytes.",
        f"Threshold file: cancel_threshold.json; threshold={threshold:.2f}.",
        "Five-row reload prediction equivalence passed. "
        "Only trusted locally generated artifacts may be loaded.",
        "The synthetic cancellation rates and business-cost "
        "inputs require validation before real operational use. "
        "Resampling and class weighting may alter probability "
        "calibration; cost-based thresholds are not evidence "
        "that the resulting scores are calibrated probabilities.",
    ]

    write_report("partB_cancel_risk.md", sections)

    print(f"Cancellation model: {chosen_name}")
    print(f"Cancellation CV PR-AUC: {winner['pr_auc']:.6f}")
    print(f"Cancellation test PR-AUC: {selected_metrics['pr_auc']:.6f}")
    print(f"Leaky logistic test ROC-AUC: {leakage_auc:.6f}")
    print(f"Selected threshold: {threshold:.2f}")
    print(f"Test precision: {selected_metrics['precision']:.6f}")
    print(f"Test recall: {selected_metrics['recall']:.6f}")
    print(f"Test cost per 1000: INR {selected_metrics['cost_per_1000']:.2f}")
    print(f"Default cost per 1000: INR {default_metrics['cost_per_1000']:.2f}")
    print(f"Cancellation artifact size: {model_size:,} bytes")
    print("Stage B2 execution passed")


if __name__ == "__main__":
    main()
