"""Validate runtime compatibility, dependencies and repository structure."""

import platform
import random
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import numpy as np

SEED = 42
ROOT = Path(__file__).resolve().parents[1]

DEPENDENCIES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "joblib": "joblib",
}

DIRECTORIES = (
    "data",
    "data/splits",
    "src",
    "scripts",
    "models",
    "reports",
    "experiments",
    "prompts",
    "app",
    "guardrails",
    "mlops",
    "tests",
    "docs",
    "docs/model_cards",
)


def verify_runtime() -> None:
    if sys.version_info[:2] not in {(3, 11), (3, 12)}:
        raise RuntimeError("Unsupported Python version")
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Virtual environment required")
    print(f"Python: {platform.python_version()}")
    print(f"Platform: {platform.system()} {platform.machine()}")


def verify_dependencies() -> None:
    for package, module in DEPENDENCIES.items():
        import_module(module)
        print(f"{package}=={version(package)}")


def verify_structure() -> None:
    missing = [
        directory for directory in DIRECTORIES
        if not (ROOT / directory).is_dir()
    ]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    print(f"Directories verified: {len(DIRECTORIES)}")


def verify_numerical_operations() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    values = np.array([1, 2, 3, 4, 5], dtype=np.float64)
    np.testing.assert_allclose(values.mean(), 3.0)
    np.testing.assert_allclose(values.sum(), 15.0)
    np.testing.assert_allclose(values.var(), 2.0)
    print("Numerical verification passed")


def main() -> None:
    verify_runtime()
    verify_dependencies()
    verify_structure()
    verify_numerical_operations()
    print("Environment verification passed")


if __name__ == "__main__":
    main()
