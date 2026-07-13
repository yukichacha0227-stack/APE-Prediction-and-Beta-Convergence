"""Physics-guided APE prediction with partially pooled beta coefficients."""

from .config import RunConfig, load_config
from .data import InputPaths


def train_pipeline(*args, **kwargs):
    from .pipeline import train_pipeline as _train_pipeline

    return _train_pipeline(*args, **kwargs)


def predict_pipeline(*args, **kwargs):
    from .pipeline import predict_pipeline as _predict_pipeline

    return _predict_pipeline(*args, **kwargs)

__all__ = [
    "InputPaths",
    "RunConfig",
    "load_config",
    "predict_pipeline",
    "train_pipeline",
]
