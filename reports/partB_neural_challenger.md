# Part B3 — Neural cancellation challenger

## 17. Network architecture

| Layer | Configuration |
| --- | --- |
| Input | 38 |
| Hidden 1 | Linear 64, BatchNorm, ReLU |
| Hidden 2 | Linear 32, BatchNorm, ReLU |
| Output | Linear 1, raw logit |

Linear layers: (38 × 64 + 64) + (64 × 32 + 32) + (32 × 1 + 1).

Batch-normalisation parameters: 2 × 64 + 2 × 32.

Formula parameter count: 4801.

Enumerated parameter count: 4801. Assertion passed.

Linear weights use He normal initialisation and zero biases. The output has no batch normalisation or ReLU activation.

## 18. Objective and optimiser

Weighted BCEWithLogitsLoss combines sigmoid and binary cross-entropy for numerical stability. Adam starts at learning rate 0.001.

Positive-class weight: 14.27744511.

## 19. Validation and mini-batch training

Training subset: 7654 orders; validation subset: 1914 orders.

The split is stratified with seed 42. Batch size is 256, with shuffling enabled. Each iteration clears gradients, performs the forward pass, calculates loss, backpropagates and updates parameters.

The fitted Stage 2 preprocessing is reused as required by the assessment. Its unsupervised statistics were estimated on all Part A training orders, including the neural validation subset. This is a limitation of the neural validation protocol, not test-set leakage.

## 20. Scheduler and early stopping

| Epoch | Training loss | Validation loss | Validation PR-AUC | Learning rate | Next learning rate |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.3069383 | 1.1703742 | 0.22586567 | 0.001 | 0.001 |
| 2 | 1.1485998 | 1.0848904 | 0.26492967 | 0.001 | 0.001 |
| 3 | 1.0876447 | 1.0633171 | 0.28443987 | 0.001 | 0.001 |
| 4 | 1.0561157 | 1.0433929 | 0.2919694 | 0.001 | 0.001 |
| 5 | 1.0239296 | 1.0380431 | 0.29206736 | 0.001 | 0.001 |
| 6 | 0.99799765 | 1.0267943 | 0.30128343 | 0.001 | 0.001 |
| 7 | 0.97627342 | 1.0352014 | 0.30030347 | 0.001 | 0.001 |
| 8 | 0.9563066 | 1.0362487 | 0.29776225 | 0.001 | 0.001 |
| 9 | 0.94044358 | 1.0415857 | 0.29876428 | 0.001 | 0.001 |
| 10 | 0.92385371 | 1.0541272 | 0.29810602 | 0.001 | 0.0005 |
| 11 | 0.91216242 | 1.0538692 | 0.29624945 | 0.0005 | 0.0005 |
| 12 | 0.89589391 | 1.0698478 | 0.29151867 | 0.0005 | 0.0005 |
| 13 | 0.8853656 | 1.0663017 | 0.29888352 | 0.0005 | 0.0005 |
| 14 | 0.87740595 | 1.071861 | 0.29416535 | 0.0005 | 0.00025 |

Early stopping triggered at epoch 14.

Best epoch: 6. Best validation AP: 0.30128343.

Checkpoint reload produced matching validation logits within 1e-6. Evaluation runs with gradients disabled.

Checkpoint SHA-256: `7e6ae6720bbcd0a0cdf2ce7c3cff90e9c57f2009900667429cfed986ec49add9`.

Checkpoint size: 25,845 bytes.

## 21. Held-out model comparison

| Model | Threshold | PR-AUC | Precision | Recall | Cost INR/1000 |
| --- | --- | --- | --- | --- | --- |
| Weighted XGBoost | 0.57 | 0.34005935 | 0.21681416 | 0.62420382 | 5179.7659 |
| PyTorch MLP | 0.73 | 0.26769528 | 0.25416667 | 0.38853503 | 5938.5452 |

The classical threshold is selected using training OOF probabilities. The neural threshold uses its own training validation probabilities and the same INR 120/15 cost function. Neither uses test labels for threshold selection.

### Serving recommendation

Retain the Stage 2 classifier for initial serving. The neural challenger does not improve both PR-AUC and operating cost in this evaluation. The classical approach is simpler to maintain and provides a more direct explanation workflow. A new validation dataset is required before making a production model replacement.

The held-out comparison is a reporting result. Production promotion requires independent validation.
