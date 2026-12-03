"""Gaussian Copula + Cholesky Structural Causal Model (prototype v2).

Causal graph:
- ``X1 -> Y <- X2`` (true causal mechanism, identical to v1: ``logit = 1.5 * X1 - 1.0 * X2``)
- ``X1 <- C -> P`` (collinear proxy of ``X1`` with ``corr(X1, P) = rho_proxy``)
- ``S1 <- U -> Y`` (spurious feature confounded with ``Y`` via Gaussian copula ``rho``)
- ``S1 <-> S2`` (collinear spurious duplicate with ``corr(S1, S2) = rho_s_dup`` and
  ``S2 _|_ eps_Y | S1``)
- ``Z`` isolated standard normal noise (negative control)
"""

from __future__ import annotations

import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from causal_foundations.scm import PROTOTYPE_Y_WEIGHTS, logistic_scm_probability

COPULA_LATENT_ORDER: tuple[str, ...] = ("X1", "P", "X2", "z_eps", "S1", "S2", "Z")
COPULA_SCM_FEATURES: list[str] = ["X1", "X2", "P", "S1", "S2", "Z"]
COPULA_SCM_CAUSAL_PARENTS: list[str] = ["X1", "X2"]
COPULA_SCM_SPURIOUS: list[str] = ["S1", "S2"]
COPULA_SCM_TARGET: str = "Y"
COPULA_SCM_TRAIN_FILE: str = "treino_forte_seed999.csv"

AMBIENTES_V2: dict[str, float] = {
    "forte": 0.80,
    "médio": 0.50,
    "fraco": 0.25,
    "nulo": 0.00,
    "invertido fraco": -0.50,
    "invertido": -0.80,
}


def _validate_correlation_param(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or abs(val) >= 1.0:
        raise ValueError(
            f"Parameter '{name}' must be a finite correlation strictly in (-1, 1); got {value!r}."
        )
    return val


def validate_covariance_matrix(sigma: np.ndarray, atol: float = 1e-10) -> np.ndarray:
    """Validate that ``sigma`` is a finite, symmetric, strictly positive-definite matrix.

    Parameters
    ----------
    sigma : np.ndarray
        Candidate covariance / correlation matrix.
    atol : float
        Numerical tolerance for symmetry check.

    Returns
    -------
    np.ndarray
        Validated 2D float array.
    """
    mat = np.asarray(sigma, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
        raise ValueError(f"Covariance matrix must be non-empty 2D square; got shape {mat.shape}.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("Covariance matrix contains non-finite values (NaN or inf).")
    if not np.allclose(mat, mat.T, atol=atol):
        raise ValueError("Covariance matrix must be symmetric.")

    eigvals = np.linalg.eigvalsh(mat)
    min_eig = float(np.min(eigvals))
    if min_eig <= 1e-12:
        raise ValueError(
            f"Covariance matrix must be strictly positive definite (min eigenvalue = {min_eig:.3e})."
        )
    try:
        np.linalg.cholesky(mat)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Cholesky decomposition failed: matrix is not positive definite.") from exc
    return mat


def copula_covariance_determinant(
    rho: float,
    rho_proxy: float = 0.75,
    rho_s_dup: float = 0.70,
) -> float:
    """Analytical determinant ``(1 - rho_proxy^2)(1 - rho_s_dup^2)(1 - rho^2)`` of ``Sigma_e``."""
    rho_val = _validate_correlation_param("rho", rho)
    proxy_val = _validate_correlation_param("rho_proxy", rho_proxy)
    s_dup_val = _validate_correlation_param("rho_s_dup", rho_s_dup)
    return float((1.0 - proxy_val**2) * (1.0 - s_dup_val**2) * (1.0 - rho_val**2))


def build_copula_covariance(
    rho: float,
    rho_proxy: float = 0.75,
    rho_s_dup: float = 0.70,
) -> np.ndarray:
    """Build and validate the 7x7 latent correlation matrix ``Sigma_e`` in ``COPULA_LATENT_ORDER``.

    Latent variable order: ``[X1, P, X2, z_eps, S1, S2, Z]``.

    Parameters
    ----------
    rho : float
        Environment-specific correlation ``corr(z_eps, S1)`` in ``(-1, 1)``.
    rho_proxy : float
        Constant correlation ``corr(X1, P)`` in ``(-1, 1)``.
    rho_s_dup : float
        Constant correlation ``corr(S1, S2)`` in ``(-1, 1)``, with
        ``corr(z_eps, S2) = rho * rho_s_dup`` so ``S2 _|_ eps_Y | S1``.
    """
    rho_val = _validate_correlation_param("rho", rho)
    proxy_val = _validate_correlation_param("rho_proxy", rho_proxy)
    s_dup_val = _validate_correlation_param("rho_s_dup", rho_s_dup)

    sigma = np.eye(len(COPULA_LATENT_ORDER), dtype=float)
    # Block (X1, P) -> indices (0, 1)
    sigma[0, 1] = sigma[1, 0] = proxy_val
    # Block (z_eps, S1, S2) -> indices (3, 4, 5)
    sigma[3, 4] = sigma[4, 3] = rho_val
    sigma[4, 5] = sigma[5, 4] = s_dup_val
    sigma[3, 5] = sigma[5, 3] = rho_val * s_dup_val

    return validate_covariance_matrix(sigma)


def generate_copula_scm(
    n: int = 2000,
    rho: float = 0.80,
    rho_proxy: float = 0.75,
    rho_s_dup: float = 0.70,
    weights: Mapping[str, float] | None = None,
    include_proxy: bool = True,
    include_s2: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a dataset from the Gaussian Copula + Cholesky SCM (v2).

    Parameters
    ----------
    n : int
        Number of rows to sample.
    rho : float
        Latent confounding correlation ``corr(z_eps, S1)`` for the environment.
    rho_proxy : float
        Collinear proxy correlation ``corr(X1, P)``.
    rho_s_dup : float
        Collinear spurious correlation ``corr(S1, S2)``.
    weights : mapping, optional
        Structural weights of ``Y`` (defaults to ``{"X1": 1.5, "X2": -1.0}``).
    include_proxy : bool
        Whether to include column ``P`` in the returned DataFrame (useful for ablations;
        omitting ``P`` preserves the exact random draws of ``X1, X2, S1, Z, Y``).
    include_s2 : bool
        Whether to include column ``S2`` in the returned DataFrame (useful for ablations).
    seed : int
        Seed for ``np.random.default_rng``.

    Returns
    -------
    pd.DataFrame
        Columns ``X1, X2, [P], S1, [S2], Z, Y``.
    """
    if n <= 0:
        raise ValueError(f"Sample size 'n' must be positive; got {n}.")

    weights_map = PROTOTYPE_Y_WEIGHTS if weights is None else dict(weights)
    sigma = build_copula_covariance(rho=rho, rho_proxy=rho_proxy, rho_s_dup=rho_s_dup)
    chol = np.linalg.cholesky(sigma)

    rng = np.random.default_rng(seed)
    z0 = rng.standard_normal((n, len(COPULA_LATENT_ORDER)))
    latent = z0 @ chol.T
    latent_cols = {name: latent[:, idx] for idx, name in enumerate(COPULA_LATENT_ORDER)}

    u_eps = np.clip(stats.norm.cdf(latent_cols["z_eps"]), 1e-12, 1.0 - 1e-12)
    eps_y = np.log(u_eps / (1.0 - u_eps))

    logit = sum(w * latent_cols[col] for col, w in weights_map.items())
    y = (logit + eps_y > 0.0).astype(int)

    data: dict[str, np.ndarray] = {
        "X1": latent_cols["X1"],
        "X2": latent_cols["X2"],
    }
    if include_proxy:
        data["P"] = latent_cols["P"]
    data["S1"] = latent_cols["S1"]
    if include_s2:
        data["S2"] = latent_cols["S2"]
    data["Z"] = latent_cols["Z"]
    data[COPULA_SCM_TARGET] = y

    return pd.DataFrame(data)


def generate_copula_environments(
    n: int = 2000,
    environments: Mapping[str, float] | None = None,
    n_seeds: int = 5,
    train_rho: float = 0.80,
    train_seed: int = 999,
    base_seed: int = 100,
    rho_proxy: float = 0.75,
    rho_s_dup: float = 0.70,
    include_proxy: bool = True,
    include_s2: bool = True,
    output_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate training and multi-environment test sets for SCM v2, optionally saving them.

    Follows the same structure as prototype v1: a dedicated training set at ``train_rho``
    (``seed = 999``) plus ``len(environments) * n_seeds`` test datasets with metadata
    columns ``ambiente``, ``rho``, and ``seed``.

    Parameters
    ----------
    n : int
        Rows per dataset (both training and each environment-seed split).
    environments : mapping, optional
        Mapping ``{environment_name: rho}`` (defaults to ``AMBIENTES_V2``).
    n_seeds : int
        Number of independent seeds per test environment.
    train_rho : float
        ``rho`` used for the training dataset.
    train_seed : int
        Seed used for the training dataset.
    base_seed : int
        Base seed for test datasets (``base_seed + 10 * env_idx + seed_idx``).
    rho_proxy : float
        Correlation ``corr(X1, P)``.
    rho_s_dup : float
        Correlation ``corr(S1, S2)``.
    include_proxy : bool
        Whether to include ``P``.
    include_s2 : bool
        Whether to include ``S2``.
    output_path : str or Path, optional
        If given, writes CSVs either into a ``.zip`` archive (when suffix is ``.zip``) or
        into a directory.

    Returns
    -------
    train : pd.DataFrame
        Training dataset (without metadata columns).
    environments_df : pd.DataFrame
        Concatenated test datasets with ``ambiente``, ``rho``, and ``seed``.
    """
    env_map = AMBIENTES_V2 if environments is None else dict(environments)
    train = generate_copula_scm(
        n=n,
        rho=train_rho,
        rho_proxy=rho_proxy,
        rho_s_dup=rho_s_dup,
        include_proxy=include_proxy,
        include_s2=include_s2,
        seed=train_seed,
    )

    frames_by_filename: dict[str, pd.DataFrame] = {}
    env_frames: list[pd.DataFrame] = []
    for env_idx, (env_name, rho_val) in enumerate(env_map.items()):
        slug = env_name.replace(" ", "_")
        for seed_idx in range(n_seeds):
            df_env = generate_copula_scm(
                n=n,
                rho=rho_val,
                rho_proxy=rho_proxy,
                rho_s_dup=rho_s_dup,
                include_proxy=include_proxy,
                include_s2=include_s2,
                seed=base_seed + 10 * env_idx + seed_idx,
            ).assign(ambiente=env_name, rho=float(rho_val), seed=seed_idx)
            frames_by_filename[f"{slug}_seed{seed_idx}.csv"] = df_env
            env_frames.append(df_env)

    environments_df = pd.concat(env_frames, ignore_index=True)

    if output_path is not None:
        out = Path(output_path)
        if out.suffix == ".zip":
            out.parent.mkdir(parents=True, exist_ok=True)
            prefix = out.stem
            with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
                for filename, frame in frames_by_filename.items():
                    archive.writestr(f"{prefix}/{filename}", frame.to_csv(index=False))
                archive.writestr(
                    f"{prefix}/{COPULA_SCM_TRAIN_FILE}",
                    train.to_csv(index=False),
                )
        else:
            out.mkdir(parents=True, exist_ok=True)
            for filename, frame in frames_by_filename.items():
                frame.to_csv(out / filename, index=False)
            train.to_csv(out / COPULA_SCM_TRAIN_FILE, index=False)

    return train, environments_df


def copula_interventional_probability(
    df: pd.DataFrame,
    interventions: Mapping[str, float | np.ndarray],
    weights: Mapping[str, float] | None = None,
) -> pd.Series:
    """True causal probability ``P(Y = 1 | do(interventions), Pa(Y) \\ interventions)``.

    In the v2 graph (``X1 -> Y <- X2``, ``X1 <- C -> P``, ``S1 <- U -> Y``, ``S1 <-> S2``),
    only interventions on ``X1`` or ``X2`` change the distribution of ``Y``. Intervening on
    ``P``, ``S1``, ``S2``, or ``Z`` leaves ``P(Y = 1 | Pa(Y))`` unchanged (with population
    mean ``~ 0.5``).
    """
    if COPULA_SCM_TARGET in interventions:
        raise ValueError("Cannot compute interventional probability of Y under do(Y = ...).")
    for col in interventions:
        if col not in df.columns:
            raise KeyError(f"Intervention column '{col}' not in DataFrame.")

    cf = df.copy()
    for col, value in interventions.items():
        cf[col] = np.broadcast_to(np.asarray(value, dtype=float), len(cf))
    return logistic_scm_probability(cf, weights=dict(weights) if weights is not None else None)


def copula_counterfactual(
    df: pd.DataFrame,
    interventions: Mapping[str, float | np.ndarray],
    rho: float | None = None,
    weights: Mapping[str, float] | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Counterfactual rows of the v2 Gaussian Copula SCM under ``do(...)``.

    Critically, unlike prototype v1 (where ``Y -> S``), in the v2 graph ``S1``, ``S2``, ``P``
    and ``Z`` are **not** descendants of ``X1``, ``X2``, or ``Y``. Therefore:

    1. **Abduction**: ``P``, ``S1``, ``S2``, and ``Z`` retain their exact observed values, and
       ``eps_Y`` is sampled from its posterior given the observed ``Y`` (and ``S1`` via the
       Gaussian copula when ``rho`` is supplied; truncated standard logistic otherwise).
    2. **Action**: overwrite the intervened columns (any subset of ``X1, X2, P, S1, S2, Z``).
    3. **Prediction**: non-intervened covariates remain fixed, and ``Y`` is recomputed with
       the abducted ``eps_Y`` (remaining identical to observed ``Y`` if neither ``X1`` nor
       ``X2`` was modified).
    """
    weights_map = PROTOTYPE_Y_WEIGHTS if weights is None else dict(weights)
    if COPULA_SCM_TARGET in interventions:
        raise ValueError("Intervene on covariates (X1, X2, P, S1, S2, Z); Y is recomputed.")
    for col in interventions:
        if col not in df.columns:
            raise KeyError(f"Intervention column '{col}' not in DataFrame.")

    rng = np.random.RandomState(random_state)
    y = df[COPULA_SCM_TARGET].to_numpy(dtype=int)

    # 1) Abduction of eps_Y consistent with observed Y (and S1 if rho is provided).
    logit = sum(w * df[c].to_numpy(dtype=float) for c, w in weights_map.items())
    cdf_cut = np.clip(1.0 / (1.0 + np.exp(logit)), 1e-12, 1.0 - 1e-12)

    if rho is not None and "S1" in df.columns:
        rho_val = _validate_correlation_param("rho", rho)
        if abs(rho_val) > 0.0:
            z_cut = stats.norm.ppf(cdf_cut)
            s1 = df["S1"].to_numpy(dtype=float)
            cond_std = np.sqrt(1.0 - rho_val**2)
            eta_cut = np.clip(stats.norm.cdf((z_cut - rho_val * s1) / cond_std), 1e-12, 1.0 - 1e-12)
            v = np.where(y == 1, rng.uniform(eta_cut, 1.0), rng.uniform(0.0, eta_cut))
            eta = stats.norm.ppf(np.clip(v, 1e-12, 1.0 - 1e-12))
            z_eps = rho_val * s1 + cond_std * eta
            u = np.clip(stats.norm.cdf(z_eps), 1e-12, 1.0 - 1e-12)
        else:
            u = np.where(y == 1, rng.uniform(cdf_cut, 1.0), rng.uniform(0.0, cdf_cut))
            u = np.clip(u, 1e-12, 1.0 - 1e-12)
    else:
        u = np.where(y == 1, rng.uniform(cdf_cut, 1.0), rng.uniform(0.0, cdf_cut))
        u = np.clip(u, 1e-12, 1.0 - 1e-12)

    eps_y = np.log(u / (1.0 - u))

    # 2) Action: overwrite intervened covariates; non-descendants (P, S1, S2, Z) stay fixed.
    cf = df.copy()
    for col, value in interventions.items():
        cf[col] = np.broadcast_to(np.asarray(value, dtype=float), len(cf))

    # 3) Prediction: only Y is a descendant of (X1, X2). If causal parents did not change,
    # logit_cf == logit and (logit + eps_y > 0) reproduces observed Y by construction.
    parents_changed = any(col in interventions for col in weights_map)
    if parents_changed:
        logit_cf = sum(w * cf[c].to_numpy(dtype=float) for c, w in weights_map.items())
        cf[COPULA_SCM_TARGET] = (logit_cf + eps_y > 0.0).astype(int)

    return cf
