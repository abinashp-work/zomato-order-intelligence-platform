"""ETA regression, model selection and residual analysis."""

import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (
    feature_names,
    make_pipeline,
    transform_features,
)
from src.modelling import (
    DATA,
    LOG_COLUMNS,
    MODELS,
    ROOT,
    SEED,
    digest,
    frame_table,
    leakage_table,
    load_partitions,
    regression_metrics,
    serialise_pipeline,
    table,
    write_report,
)

TARGET = "delivery_time_min"
SCORING = "neg_root_mean_squared_error"


def segment_metrics(frame, prediction):
    result = frame[["city", "distance_km", TARGET]].copy()
    result["prediction"] = prediction
    result["residual"] = result[TARGET] - prediction

    result["distance_band"] = pd.cut(
        result["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"],
    )

    def summarise(group):
        return (
            len(group),
            float(np.sqrt(np.mean(group["residual"] ** 2))),
            float(group["residual"].std(ddof=1)),
        )

    cities = [
        (city, *summarise(group))
        for city, group in result.groupby("city")
    ]

    bands = [
        (name, *summarise(group))
        for name, group in result.groupby(
            "distance_band", observed=True
        )
    ]

    missing = result.loc[result["distance_km"].isna()]

    if len(missing):
        bands.append(("distance missing", *summarise(missing)))

    assert sum(row[1] for row in bands) == len(result)

    return result, cities, bands


def main():
    train, test = load_partitions()
    frequency = train["restaurant_id"].value_counts().to_dict()
    version = digest(DATA / "train.csv")

    fit, validation = train_test_split(
        train, test_size=0.2, random_state=SEED
    )

    y = train[TARGET]
    y_fit = fit[TARGET]
    y_val = validation[TARGET]

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    runs = []
    candidates = []
    search_tables = {}
    fitted_regularised = {}

    def record(
        name, pipeline, parameters, mean=None,
        std=None, notes="", eligible=True,
    ):
        fitted = clone(pipeline).set_params(**parameters)
        fitted.fit(fit, y_fit)

        val_rmse = float(
            root_mean_squared_error(
                y_val, fitted.predict(validation)
            )
        )

        run = {
            "run_id": f"ETA-{len(runs) + 1:03d}",
            "model": name,
            "data_version": version,
            "params_json": json.dumps(
                parameters, sort_keys=True, default=str
            ),
            "cv_rmse_mean": mean,
            "cv_rmse_std": std,
            "val_rmse": val_rmse,
            "test_rmse": None,
            "test_mae": None,
            "test_r2": None,
            "notes": notes,
        }

        runs.append(run)

        if eligible:
            candidates.append((val_rmse, name, fitted, parameters))

        return fitted, val_rmse

    baseline = make_pipeline(
        DummyRegressor(strategy="mean"), frequency
    )

    record(
        "Training mean", baseline, {},
        notes="Baseline; excluded from candidate selection.",
        eligible=False,
    )

    linear = make_pipeline(
        LinearRegression(), frequency, linear=True
    )

    linear_fit, _ = record(
        "Linear regression", linear, {},
        notes="Unregularised linear baseline.",
    )

    linear_matrix = transform_features(linear_fit, fit)
    columns = linear_matrix.shape[1] + 1

    rank = int(np.linalg.matrix_rank(
        np.column_stack([np.ones(len(linear_matrix)), linear_matrix])
    ))

    assert rank == columns, f"Rank deficiency: {rank}/{columns}"
    print(f"Linear design rank: {rank}/{columns}")

    def search(name, pipeline, parameters, randomised=False):
        if randomised:
            estimator = RandomizedSearchCV(
                pipeline,
                parameters,
                n_iter=20,
                scoring=SCORING,
                cv=cv,
                random_state=SEED,
                n_jobs=1,
                refit=False,
                error_score="raise",
            )
        else:
            estimator = GridSearchCV(
                pipeline,
                parameters,
                scoring=SCORING,
                cv=cv,
                n_jobs=1,
                refit=False,
                error_score="raise",
            )

        estimator.fit(train, y)
        results = estimator.cv_results_
        rows = []

        best_index = int(np.argmax(results["mean_test_score"]))
        best_fitted = None
        best_parameters = None

        for index, params in enumerate(results["params"]):
            mean = float(-results["mean_test_score"][index])
            std = float(results["std_test_score"][index])

            fitted, val_rmse = record(
                name,
                pipeline,
                params,
                mean,
                std,
                notes="Five-fold CV and common 80/20 validation.",
                eligible=(index == best_index),
            )

            rows.append((
                json.dumps(params, sort_keys=True, default=str),
                mean,
                std,
                val_rmse,
            ))

            if index == best_index:
                best_fitted = fitted
                best_parameters = params

        search_tables[name] = rows
        print(f"{name}: {len(rows)} configurations evaluated")

        return best_fitted, best_parameters

    knn = make_pipeline(
        KNeighborsRegressor(n_jobs=2), frequency
    )

    _, knn_parameters = search(
        "KNN",
        knn,
        {"model__n_neighbors": list(range(3, 32, 2))},
    )

    penalties = np.logspace(-4, 2, 8).tolist()

    for name, estimator, parameters in (
        ("Ridge", Ridge(), {"model__alpha": penalties}),
        (
            "Lasso",
            Lasso(max_iter=20000, random_state=SEED),
            {"model__alpha": penalties},
        ),
        (
            "ElasticNet",
            ElasticNet(max_iter=20000, random_state=SEED),
            {"model__alpha": penalties, "model__l1_ratio": [0.2, 0.5, 0.8]},
        ),
    ):
        pipeline = make_pipeline(
            estimator, frequency, linear=True
        )

        fitted, best_parameters = search(
            name, pipeline, parameters
        )

        fitted_regularised[name] = (fitted, best_parameters)

    forest = make_pipeline(
        RandomForestRegressor(
            n_estimators=160,
            min_samples_leaf=10,
            max_depth=16,
            bootstrap=True,
            oob_score=True,
            random_state=SEED,
            n_jobs=2,
        ),
        frequency,
    )

    forest_fit, forest_val_rmse = record(
        "Random forest",
        forest,
        {},
        notes="OOB estimate and common validation split.",
    )

    forest_model = forest_fit.named_steps["model"]

    oob_r2 = float(forest_model.oob_score_)
    val_r2 = float(
        r2_score(y_val, forest_fit.predict(validation))
    )

    forest_names = feature_names(forest_fit)

    impurity = sorted(
        zip(forest_names, forest_model.feature_importances_),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:5]

    val_matrix = transform_features(forest_fit, validation)

    permuted = permutation_importance(
        forest_model,
        val_matrix,
        y_val,
        scoring=SCORING,
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
    )

    permutation = sorted(
        zip(forest_names, permuted.importances_mean),
        key=lambda item: item[1],
        reverse=True,
    )[:5]

    xgb = make_pipeline(
        XGBRegressor(
            n_estimators=160,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=SEED,
            n_jobs=2,
        ),
        frequency,
    )

    _, xgb_parameters = search(
        "XGBoost",
        xgb,
        {
            "model__max_depth": randint(2, 7),
            "model__learning_rate": uniform(0.025, 0.125),
            "model__min_child_weight": randint(1, 9),
            "model__subsample": uniform(0.7, 0.3),
            "model__colsample_bytree": uniform(0.7, 0.3),
        },
        randomised=True,
    )

    early_pipeline = clone(xgb).set_params(**xgb_parameters)

    feature_step = early_pipeline.named_steps["features"]
    preprocessor = early_pipeline.named_steps["preprocess"]

    fit_features = feature_step.fit_transform(fit)
    val_features = feature_step.transform(validation)

    fit_matrix = preprocessor.fit_transform(fit_features)
    validation_matrix = preprocessor.transform(val_features)

    early_model = early_pipeline.named_steps["model"]
    early_model.set_params(
        n_estimators=800,
        early_stopping_rounds=25,
        eval_metric="rmse",
    )

    early_model.fit(
        fit_matrix,
        y_fit,
        eval_set=[(validation_matrix, y_val)],
        verbose=False,
    )

    best_iteration = int(early_model.best_iteration)
    best_trees = best_iteration + 1

    early_rmse = float(
        root_mean_squared_error(
            y_val, early_pipeline.predict(validation)
        )
    )

    early_parameters = {
        **xgb_parameters,
        "model__n_estimators": best_trees,
        "model__early_stopping_rounds": None,
    }

    runs.append({
        "run_id": f"ETA-{len(runs) + 1:03d}",
        "model": "XGBoost early stopping",
        "data_version": version,
        "params_json": json.dumps(
            early_parameters, default=str, sort_keys=True
        ),
        "cv_rmse_mean": None,
        "cv_rmse_std": None,
        "val_rmse": early_rmse,
        "test_rmse": None,
        "test_mae": None,
        "test_r2": None,
        "notes": f"Early stopping best iteration {best_iteration}.",
    })

    candidates.append((
        early_rmse,
        "XGBoost early stopping",
        early_pipeline,
        early_parameters,
    ))

    print(f"XGBoost best iteration: {best_iteration}")

    linear_names = feature_names(linear_fit)
    coefficients = linear_fit.named_steps["model"].coef_

    top_coefficients = sorted(
        zip(linear_names, coefficients),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:3]

    encoder = (
        linear_fit.named_steps["preprocess"]
        .named_transformers_["cat"]
        .named_steps["encode"]
    )

    category_columns = (
        linear_fit.named_steps["preprocess"]
        .transformers_[1][2]
    )

    baselines = {
        name: str(categories[0])
        for name, categories in zip(
            category_columns, encoder.categories_
        )
    }

    lasso_fit, lasso_params = fitted_regularised["Lasso"]

    lasso_names = feature_names(lasso_fit)
    zeroed = lasso_names[
        lasso_fit.named_steps["model"].coef_ == 0
    ].tolist()

    chosen_val, chosen_name, chosen, chosen_parameters = min(
        candidates,
        key=lambda item: item[0],
    )

    final = clone(chosen)

    if chosen_name == "XGBoost early stopping":
        final.set_params(**chosen_parameters)

    final.fit(train, y)

    prediction = final.predict(test)
    y_test = test[TARGET]

    assert np.isfinite(prediction).all()

    metrics = regression_metrics(y_test, prediction)

    mean_prediction = np.full(
        len(test), float(y.mean())
    )

    baseline_rmse = float(
        root_mean_squared_error(y_test, mean_prediction)
    )

    improvement = 1 - metrics["rmse"] / baseline_rmse

    result, cities, bands = segment_metrics(test, prediction)

    forest_test_r2 = (
        metrics["r2"]
        if chosen_name == "Random forest"
        else float(r2_score(
            y_test, forest_fit.predict(test)
        ))
    )

    path = MODELS / "eta_pipeline.joblib"
    model_hash, model_size = serialise_pipeline(final, path)

    restored = joblib.load(path)

    np.testing.assert_allclose(
        restored.predict(test.head(5)),
        prediction[:5],
        atol=1e-8,
        rtol=0,
    )

    runs.append({
        "run_id": "FINAL",
        "model": chosen_name,
        "data_version": version,
        "params_json": json.dumps(
            chosen_parameters, default=str, sort_keys=True
        ),
        "cv_rmse_mean": None,
        "cv_rmse_std": None,
        "val_rmse": chosen_val,
        "test_rmse": metrics["rmse"],
        "test_mae": metrics["mae"],
        "test_r2": metrics["r2"],
        "notes": "Selected on validation; refitted on full training set.",
    })

    log = pd.DataFrame(runs, columns=LOG_COLUMNS)

    assert len(log) >= 12
    assert log["data_version"].eq(version).all()
    assert log["run_id"].is_unique

    assert log.loc[
        log["run_id"].ne("FINAL"),
        ["test_rmse", "test_mae", "test_r2"],
    ].isna().all().all()

    log.to_csv(
        ROOT / "experiments" / "experiment_log.csv",
        index=False,
        lineterminator="\n",
    )

    regularisation = [
        (name, json.dumps(params, default=str, sort_keys=True))
        for name, (_, params) in fitted_regularised.items()
    ]

    coefficient_rows = []

    for name, value in top_coefficients:
        description = "Minutes per one training standard deviation."

        if name.startswith("cat__"):
            for category, reference in baselines.items():
                if name.startswith(f"cat__{category}_"):
                    description = f"Minutes relative to {reference}."
                    break

        coefficient_rows.append((name, value, description))

    observed_bands = [
        row for row in bands if row[0] != "distance missing"
    ]

    band_spreads = {
        row[0]: row[3] for row in observed_bands
    }

    widening = (
        band_spreads.get("short", 0)
        < band_spreads.get("medium", 0)
        < band_spreads.get("long", 0)
    )

    worst_band = max(bands, key=lambda row: row[2])

    sections = [
        "# Part B1 — Delivery-time regression",
        "## 1. Problem definition",
        "Predict delivery_time_min at order time. The primary "
        "metric is RMSE in minutes. The baseline predicts the "
        "training mean. The target is a reduction of at least 30%.",
        "## 2. Features and leakage",
        leakage_table(),
        "Frequency counts use only training orders, contain no "
        "target information and are embedded in the transformer. "
        "Imputation, scaling and category encoding are fitted "
        "within each estimator pipeline.",
        "The preparation-time assumption requires an estimate "
        "available before delivery, not a realised future duration.",
        f"Linear design rank including intercept: {rank}/{columns}.",
        "## 3. Linear and distance-based models",
        table(
            ("Coefficient", "Value", "Interpretation"),
            coefficient_rows,
        ),
        table(("Category", "Reference"), baselines.items()),
        f"Selected KNN parameters: {knn_parameters}.",
        "## 4. Regularisation",
        table(("Model", "Chosen parameters"), regularisation),
        f"Lasso zero coefficients: {len(zeroed)}.",
        "Zeroed features: " + (", ".join(zeroed) or "None"),
        "L1 regularisation can create exact zeros because its "
        "penalty is non-differentiable at zero. L2 regularisation "
        "continuously shrinks coefficients without generally "
        "setting them exactly to zero. A zeroed dummy has the "
        "same fitted contribution as its reference category.",
        "## 5. Tree ensembles",
        table(
            ("Random forest measure", "Value"),
            [
                ("OOB R-squared", oob_r2),
                ("Validation R-squared", val_r2),
                ("Validation RMSE", forest_val_rmse),
                ("Test R-squared; reporting only", forest_test_r2),
            ],
        ),
        "### Impurity importance",
        table(("Feature", "Importance"), impurity),
        "### Permutation importance",
        table(("Feature", "RMSE increase"), permutation),
        "Impurity importance can favour features with many "
        "split opportunities. Permutation importance measures "
        "validation performance deterioration and can be "
        "diluted by correlated predictors.",
        f"XGBoost early stopping best iteration: {best_iteration}; "
        f"final tree count: {best_trees}; validation RMSE: {early_rmse:.6f}.",
        "## 6. Validation and experiment tracking",
        "Five-fold shuffled CV with seed 42 selects configurations "
        "within each tuned family. The common 80/20 ETA validation "
        "split compares candidates. Early stopping is restricted "
        "to the separate XGBoost validation fit. The selected "
        "model is refitted on the entire training partition.",
    ]

    for name, rows in search_tables.items():
        sections.extend([
            f"### {name} search",
            table(
                ("Parameters", "CV RMSE mean", "CV RMSE SD", "Validation RMSE"),
                rows,
            ),
        ])

    sections.extend([
        "### Candidate selection",
        table(
            ("Model", "Validation RMSE"),
            [(name, value) for value, name, _, _ in candidates],
        ),
        f"Selected model: {chosen_name}.",
        f"Experiment data version: `{version}`.",
        "The experiment register contains exactly one FINAL row "
        "with test metrics. Baseline and forest reporting figures "
        "do not participate in selection.",
        "## 7. Held-out performance",
        table(
            ("Metric", "Value"),
            [
                ("Baseline RMSE", baseline_rmse),
                ("Final RMSE", metrics["rmse"]),
                ("Final MAE", metrics["mae"]),
                ("Final R-squared", metrics["r2"]),
                ("RMSE reduction, percent", improvement * 100),
                ("30 percent criterion", "Met" if improvement >= 0.30 else "Not met"),
                ("Residual mean", result["residual"].mean()),
                ("Residual standard deviation", result["residual"].std(ddof=1)),
            ],
        ),
        f"The mean absolute estimation error is "
        f"{metrics['mae']:.2f} minutes.",
        "### City segments",
        table(("City", "Orders", "RMSE", "Residual SD"), cities),
        "### Distance segments",
        "Short: at most 3 km; medium: above 3 and at most 7 km; "
        "long: above 7 km. Missing distance is a separate segment.",
        table(("Distance", "Orders", "RMSE", "Residual SD"), bands),
        (
            "Residual spread increases across the three observed "
            "distance bands. Wider ETA intervals should be "
            "considered for longer deliveries."
            if widening else
            "Residual spread does not increase monotonically "
            "across the three observed distance bands. Interval "
            "width should reflect measured segment-specific errors."
        ),
        f"The least reliable distance segment is {worst_band[0]}, "
        f"with RMSE {worst_band[2]:.2f} minutes.",
        "The dataset is synthetic; operational reliability on "
        "real orders has not been established.",
        "Repeated tuning against the same training validation "
        "partition can produce optimistic validation estimates.",
        "## 8. Model artifact",
        f"File: `{path.name}`.",
        f"SHA-256: `{model_hash}`.",
        f"Size: {model_size:,} bytes.",
        "Reloaded predictions agree for five test orders. "
        "Never load a joblib artifact from an untrusted source.",
    ])

    write_report("partB_eta_model.md", sections)

    print(f"ETA model: {chosen_name}")
    print(f"ETA baseline RMSE: {baseline_rmse:.6f}")
    print(f"ETA final RMSE: {metrics['rmse']:.6f}")
    print(f"ETA final MAE: {metrics['mae']:.6f}")
    print(f"ETA final R2: {metrics['r2']:.6f}")
    print(f"RMSE reduction: {improvement:.2%}")
    print(f"Experiment runs: {len(log)}")
    print(f"ETA artifact size: {model_size:,} bytes")
    print("Stage B1 execution passed")


if __name__ == "__main__":
    main()
