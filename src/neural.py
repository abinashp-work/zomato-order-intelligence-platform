"""Cancellation-risk multilayer perceptron."""

import torch
from torch import nn


class CancellationMLP(nn.Module):

    def __init__(self, input_size: int):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(
                    layer.weight,
                    mode="fan_in",
                    nonlinearity="relu",
                )
                nn.init.zeros_(layer.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(-1)


def expected_parameter_count(input_size: int) -> int:
    linear_parameters = (
        input_size * 64 + 64
        + 64 * 32 + 32
        + 32 + 1
    )

    batch_normalisation = 2 * 64 + 2 * 32

    return linear_parameters + batch_normalisation
