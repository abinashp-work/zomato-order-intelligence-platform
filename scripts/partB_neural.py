"""Train and evaluate the cancellation neural challenger."""

import copy
import json
import random

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import transform_features
from src.modelling import (
    MODELS,
    SEED,
    classification_metrics,
    digest,
    load_partitions,
    table,
    threshold_sweep,
    write_report,
)
from src.neural import CancellationMLP, expected_parameter_count

BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8


def seed_runtime():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def logits(model, inputs):
    model.eval()
    return model(inputs)


def main():
    seed_runtime()

    train, test = load_partitions()

    pipeline = joblib.load(
        MODELS / "cancel_pipeline.joblib"
    )

    stage2 = json.loads(
        (MODELS / "cancel_threshold.json").read_text()
    )

    indices = np.arange(len(train))
    y = train["cancelled"].to_numpy(dtype=int)
    y_test = test["cancelled"].to_numpy(dtype=int)

    fitting, validation = train_test_split(
        indices,
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )

    # The brief requires reuse of the fitted Stage 2 preprocessing.
    matrix = transform_features(pipeline, train)

    X = torch.as_tensor(matrix, dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.float32)

    X_fit, y_fit = X[fitting], labels[fitting]
    X_val, y_val = X[validation], labels[validation]

    input_size = X.shape[1]

    model = CancellationMLP(input_size)

    expected = expected_parameter_count(input_size)
    measured = sum(p.numel() for p in model.parameters())

    assert expected == measured

    print(f"MLP input features: {input_size}")
    print(f"Parameter formula: {expected}")
    print(f"Parameter enumeration: {measured}")

    dataset = TensorDataset(X_fit, y_fit)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        drop_last=len(dataset) % BATCH_SIZE == 1,
        num_workers=0,
    )

    positive_weight = float(
        (len(y_fit) - y_fit.sum().item()) / y_fit.sum().item()
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight)
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )

    best_ap = -np.inf
    best_state = None
    best_logits = None
    best_epoch = 0
    stale_epochs = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        total_loss = 0.0
        examples = 0
        learning_rate = optimizer.param_groups[0]["lr"]

        for features, target in loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(features)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            count = len(target)
            total_loss += loss.item() * count
            examples += count

        validation_logits = logits(model, X_val)
        validation_loss = float(
            criterion(validation_logits, y_val).item()
        )

        probability = torch.sigmoid(
            validation_logits
        ).numpy()

        validation_ap = float(average_precision_score(
            y[validation], probability
        ))

        scheduler.step(validation_ap)

        next_lr = optimizer.param_groups[0]["lr"]

        history.append((
            epoch,
            total_loss / examples,
            validation_loss,
            validation_ap,
            learning_rate,
            next_lr,
        ))

        print(
            f"Epoch {epoch:02d}: "
            f"loss={total_loss / examples:.6f}, "
            f"val_ap={validation_ap:.6f}, "
            f"lr={learning_rate:.7g}",
            flush=True,
        )

        if validation_ap > best_ap + 1e-6:
            best_ap = validation_ap
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_logits = validation_logits.detach().clone()
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= PATIENCE:
            break

    assert best_state is not None

    model.load_state_dict(best_state)

    path = MODELS / "cancel_mlp.pt"
    torch.save(model.state_dict(), path)

    restored = CancellationMLP(input_size)

    restored.load_state_dict(
        torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
    )

    restored_logits = logits(restored, X_val)

    torch.testing.assert_close(
        restored_logits,
        best_logits,
        atol=1e-6,
        rtol=0,
    )

    validation_probability = torch.sigmoid(
        restored_logits
    ).numpy()

    threshold_result, _ = threshold_sweep(
        y[validation], validation_probability
    )

    neural_threshold = threshold_result["threshold"]

    test_matrix = transform_features(pipeline, test)

    X_test = torch.as_tensor(
        test_matrix, dtype=torch.float32
    )

    neural_probability = torch.sigmoid(
        logits(restored, X_test)
    ).numpy()

    classical_probability = pipeline.predict_proba(test)[:, 1]

    neural_metrics = classification_metrics(
        y_test, neural_probability, neural_threshold
    )

    classical_metrics = classification_metrics(
        y_test, classical_probability, stage2["threshold"]
    )

    size = path.stat().st_size
    assert size < 25_000_000

    lower_cost = (
        neural_metrics["cost_per_1000"]
        < classical_metrics["cost_per_1000"]
    )

    higher_ap = (
        neural_metrics["pr_auc"]
        > classical_metrics["pr_auc"]
    )

    if lower_cost and higher_ap:
        recommendation = (
            "The neural challenger warrants further validation "
            "because its observed PR-AUC is higher and its "
            "operating cost is lower. The classical pipeline "
            "should remain the initial serving baseline until "
            "the neural advantage is confirmed on new data. "
            "The challenger adds training and interpretation "
            "complexity, including dependence on the shared "
            "preprocessing artifact."
        )
    else:
        recommendation = (
            "Retain the Stage 2 classifier for initial serving. "
            "The neural challenger does not improve both "
            "PR-AUC and operating cost in this evaluation. "
            "The classical approach is simpler to maintain "
            "and provides a more direct explanation workflow. "
            "A new validation dataset is required before "
            "making a production model replacement."
        )

    stopped = (
        f"Early stopping triggered at epoch {len(history)}."
        if stale_epochs >= PATIENCE
        else "The training loop reached its epoch limit."
    )

    sections = [
        "# Part B3 — Neural cancellation challenger",
        "## 17. Network architecture",
        table(
            ("Layer", "Configuration"),
            [
                ("Input", input_size),
                ("Hidden 1", "Linear 64, BatchNorm, ReLU"),
                ("Hidden 2", "Linear 32, BatchNorm, ReLU"),
                ("Output", "Linear 1, raw logit"),
            ],
        ),
        f"Linear layers: ({input_size} × 64 + 64) "
        "+ (64 × 32 + 32) + (32 × 1 + 1).",
        "Batch-normalisation parameters: 2 × 64 + 2 × 32.",
        f"Formula parameter count: {expected}.",
        f"Enumerated parameter count: {measured}. Assertion passed.",
        "Linear weights use He normal initialisation and "
        "zero biases. The output has no batch normalisation "
        "or ReLU activation.",
        "## 18. Objective and optimiser",
        "Weighted BCEWithLogitsLoss combines sigmoid and "
        "binary cross-entropy for numerical stability. "
        "Adam starts at learning rate 0.001.",
        f"Positive-class weight: {positive_weight:.8f}.",
        "## 19. Validation and mini-batch training",
        f"Training subset: {len(fitting)} orders; "
        f"validation subset: {len(validation)} orders.",
        "The split is stratified with seed 42. Batch size is "
        "256, with shuffling enabled. Each iteration clears "
        "gradients, performs the forward pass, calculates loss, "
        "backpropagates and updates parameters.",
        "The fitted Stage 2 preprocessing is reused as required "
        "by the assessment. Its unsupervised statistics were "
        "estimated on all Part A training orders, including "
        "the neural validation subset. This is a limitation "
        "of the neural validation protocol, not test-set leakage.",
        "## 20. Scheduler and early stopping",
        table(
            (
                "Epoch", "Training loss", "Validation loss",
                "Validation PR-AUC", "Learning rate", "Next learning rate",
            ),
            history,
        ),
        stopped,
        f"Best epoch: {best_epoch}. Best validation AP: {best_ap:.8f}.",
        "Checkpoint reload produced matching validation logits "
        "within 1e-6. Evaluation runs with gradients disabled.",
        f"Checkpoint SHA-256: `{digest(path)}`.",
        f"Checkpoint size: {size:,} bytes.",
        "## 21. Held-out model comparison",
        table(
            (
                "Model", "Threshold", "PR-AUC",
                "Precision", "Recall", "Cost INR/1000",
            ),
            [
                (
                    stage2["model"],
                    stage2["threshold"],
                    classical_metrics["pr_auc"],
                    classical_metrics["precision"],
                    classical_metrics["recall"],
                    classical_metrics["cost_per_1000"],
                ),
                (
                    "PyTorch MLP",
                    neural_threshold,
                    neural_metrics["pr_auc"],
                    neural_metrics["precision"],
                    neural_metrics["recall"],
                    neural_metrics["cost_per_1000"],
                ),
            ],
        ),
        "The classical threshold is selected using training OOF "
        "probabilities. The neural threshold uses its own "
        "training validation probabilities and the same "
        "INR 120/15 cost function. Neither uses test labels "
        "for threshold selection.",
        "### Serving recommendation",
        recommendation,
        "The held-out comparison is a reporting result. "
        "Production promotion requires independent validation.",
    ]

    write_report(
        "partB_neural_challenger.md",
        sections,
    )

    print(f"Best MLP epoch: {best_epoch}")
    print(f"Best MLP validation PR-AUC: {best_ap:.6f}")
    print(f"MLP threshold: {neural_threshold:.2f}")
    print(f"MLP test PR-AUC: {neural_metrics['pr_auc']:.6f}")
    print(f"MLP test precision: {neural_metrics['precision']:.6f}")
    print(f"MLP test recall: {neural_metrics['recall']:.6f}")
    print(f"MLP cost per 1000: INR {neural_metrics['cost_per_1000']:.2f}")
    print(f"Classical cost per 1000: INR {classical_metrics['cost_per_1000']:.2f}")
    print("Checkpoint reload equivalence passed")
    print("Stage B3 execution passed")


if __name__ == "__main__":
    main()
