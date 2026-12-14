"""Standardized squared Mahalanobis distance with fixed identity shrinkage."""

import numpy as np
import pandas as pd

from .track_a import check_calibration, predictors

BOUNDARY = "shrinkage_mahalanobis"


def fit_boundary(frame: pd.DataFrame, k: int, cfg: dict) -> list[dict]:
    """Estimate distinct reference distributions for delta and absolute inputs."""
    check_calibration(frame, cfg)
    x, cold = predictors(frame, k, cfg)
    weight = cfg["shrinkage"]
    models = []
    for mask in (~cold, cold):
        sample = x[mask]
        mean, scale = sample.mean(axis=0), sample.std(axis=0, ddof=1)
        z = (sample - mean) / scale
        cov = (1 - weight) * np.cov(z.T) + weight * np.eye(z.shape[1])
        np.linalg.cholesky(cov)
        precision = np.linalg.inv(cov)
        models.append(dict(mean=mean, scale=scale, covariance=cov,
                           precision=(precision + precision.T) / 2, n=len(sample)))
    return models


def distances(x: np.ndarray, cold: np.ndarray, models: list[dict]) -> np.ndarray:
    """Score each observation in the appropriate six-dimensional space."""
    result = np.empty(len(x))
    for mask, model in zip((~cold, cold), models, strict=True):
        z = (x[mask] - model["mean"]) / model["scale"]
        result[mask] = np.einsum("ij,jk,ik->i", z, model["precision"], z)
    return result


def matrix_health(models: list[dict]) -> dict:
    """Report both covariance and precision spectra by reference group."""
    return {
        group: {name: {"min_eigenvalue": float(np.linalg.eigvalsh(model[name])[0]),
                       "condition": float(np.linalg.cond(model[name]))}
                for name in ("covariance", "precision")}
        for group, model in zip(("post", "warmup"), models, strict=True)
    }
