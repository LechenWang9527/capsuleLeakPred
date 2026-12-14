"""Two-component EM and marginal Mahalanobis scores for six sensor inputs."""
import numpy as np

_DIRECTION_SIGNS = np.array([1., 1., -1., -1., 1., 1.])
_GROUPS = (slice(0, 2), slice(2, 4), slice(4, 6))


def _floor_covariance(cov: np.ndarray, floor: float) -> np.ndarray:
    """Symmetrize a covariance matrix and clamp eigenvalues from below at floor."""
    sym_cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym_cov)
    eigvals = np.maximum(eigvals, floor)
    floored = (eigvecs * eigvals) @ eigvecs.T
    return 0.5 * (floored + floored.T)


def _chol_mahalanobis_sq(diff: np.ndarray, chol: np.ndarray) -> np.ndarray:
    """Compute squared Mahalanobis distances using a lower Cholesky factor."""
    solved = np.linalg.solve(chol, diff.T)
    return np.sum(solved * solved, axis=0)


def fit_gmm(z: np.ndarray, floor: float, tol: float, max_iter: int) -> dict:
    """Fit two full Gaussians using a deterministic PC1 split and total log likelihood."""
    centered = z - z.mean(axis=0)
    pc1 = np.linalg.svd(centered, full_matrices=False)[2][0]
    if pc1[np.argmax(np.abs(pc1))] < 0:
        pc1 = -pc1
    proj = centered @ pc1
    first = proj <= np.median(proj)
    resp = np.column_stack((first, ~first)).astype(float)
    prev_loglik = -np.inf
    constant = z.shape[1] * np.log(2 * np.pi)
    for iterations in range(max_iter + 1):
        counts = resp.sum(axis=0)
        weights = counts / len(z)
        means = (resp.T @ z) / counts[:, None]
        covs, log_prob = [], []
        for k, mean in enumerate(means):
            diff = z - mean
            cov = _floor_covariance((diff.T * resp[:, k]) @ diff / counts[k], floor)
            covs.append(cov)
            chol = np.linalg.cholesky(cov)
            log_det = 2 * np.log(np.diag(chol)).sum()
            d2 = _chol_mahalanobis_sq(diff, chol)
            log_prob.append(np.log(weights[k]) - 0.5 * (constant + log_det + d2))
        log_norm = np.logaddexp(*log_prob)
        loglik = log_norm.sum()
        converged = abs(loglik - prev_loglik) <= tol
        if converged:
            break
        resp = np.exp(np.column_stack(log_prob) - log_norm[:, None])
        prev_loglik = loglik
    return dict(weights=weights, means=means, covs=np.array(covs),
                iterations=iterations, converged=converged, loglik=loglik)


def scores(z: np.ndarray, means: np.ndarray, covs: np.ndarray,
           grouped: bool, directional: bool) -> np.ndarray:
    """Use the nearest component after taking the largest eligible block distance."""
    components = []
    for mean, cov in zip(means, covs, strict=True):
        blocks = []
        for sl in _GROUPS if grouped else (slice(None),):
            diff = z[:, sl] - mean[sl]
            d2 = _chol_mahalanobis_sq(diff, np.linalg.cholesky(cov[sl, sl]))
            if directional:
                dir_mask = np.all(diff * _DIRECTION_SIGNS[sl] > 0.0, axis=1)
                d2 = np.where(dir_mask, d2, 0.0)
            blocks.append(d2)
        components.append(np.max(blocks, axis=0))
    return np.min(components, axis=0)
