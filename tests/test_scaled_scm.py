"""Tests for the configurable-size SCM (columns x rows)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causal_foundations import (
    COPULA_SCM_FEATURES,
    SIZE_GRID_COLUMNS,
    ScaledSCMSpec,
    default_causal_weights,
    generate_scaled_environments,
    generate_scaled_scm,
    generate_size_grid,
    load_copula_environments,
    scaled_scm_probability,
)


def test_default_spec_matches_v2_layout() -> None:
    spec = ScaledSCMSpec()
    assert spec.n_features == len(COPULA_SCM_FEATURES) == 6
    assert spec.weights == {"X1": 1.5, "X2": -1.0}
    df = generate_scaled_scm(spec, n=100, seed=1)
    assert list(df.columns) == spec.features + ["Y"]


@pytest.mark.parametrize("spec", SIZE_GRID_COLUMNS)
@pytest.mark.parametrize("n", [50, 777])
def test_shape_follows_spec(spec: ScaledSCMSpec, n: int) -> None:
    df = generate_scaled_scm(spec, n=n, rho=0.5, seed=3)
    assert df.shape == (n, spec.n_features + 1)
    assert sum(len(g) for g in spec.groups.values()) == spec.n_features
    assert not df.isna().any().any()


def test_statistical_structure_no_reverse_causation() -> None:
    spec = ScaledSCMSpec(n_causal=3, n_proxy=3, n_spurious=3, n_noise=2)
    df = generate_scaled_scm(spec, n=30_000, rho=0.8, seed=11)
    # Proxies, duplicates and noise follow the requested correlations.
    assert abs(df.X1.corr(df.P1) - spec.rho_proxy) < 0.02
    assert abs(df.X2.corr(df.P2) - spec.rho_proxy) < 0.02
    assert abs(df.S1.corr(df.S2) - spec.rho_s_dup) < 0.02
    assert abs(df.S1.corr(df.S3) - spec.rho_s_dup) < 0.02
    # Spurious columns are independent of the causes (they are not children of X or Y).
    for s in spec.spurious:
        for x in spec.causal:
            assert abs(df[s].corr(df[x])) < 0.03
    assert abs(df.Z1.corr(df.Y)) < 0.03
    # But marginally associated with Y through the latent confounder.
    assert df.S1.corr(df.Y) > 0.3
    # Partial effect: conditioning on S1 removes the duplicates' association with eps_Y,
    # so S2 is much weaker than S1 on Y at fixed causes.
    assert df.S2.corr(df.Y) < df.S1.corr(df.Y)


def test_environment_shift_only_changes_spurious_association() -> None:
    spec = ScaledSCMSpec()
    hi = generate_scaled_scm(spec, n=20_000, rho=0.8, seed=5)
    lo = generate_scaled_scm(spec, n=20_000, rho=-0.8, seed=5)
    nul = generate_scaled_scm(spec, n=20_000, rho=0.0, seed=5)
    assert hi.S1.corr(hi.Y) > 0.3 > -0.3 > lo.S1.corr(lo.Y)
    assert abs(nul.S1.corr(nul.Y)) < 0.03
    # Mechanism of Y is unchanged: same X-marginals and Y balance.
    for df in (hi, lo, nul):
        assert abs(df.Y.mean() - 0.5) < 0.02
    np.testing.assert_allclose(hi[spec.causal].to_numpy(), lo[spec.causal].to_numpy())


def test_true_probability_ignores_non_causes() -> None:
    spec = ScaledSCMSpec(n_causal=3)
    df = generate_scaled_scm(spec, n=500, seed=2)
    p = scaled_scm_probability(df, spec)
    logit = 1.5 * df.X1 - 1.0 * df.X2 + spec.weights["X3"] * df.X3
    np.testing.assert_allclose(p, 1 / (1 + np.exp(-logit)))


def test_determinism_and_seed_variation() -> None:
    a = generate_scaled_scm(n=200, seed=9)
    b = generate_scaled_scm(n=200, seed=9)
    c = generate_scaled_scm(n=200, seed=10)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_causal": 0},
        {"n_spurious": 0},
        {"n_proxy": -1},
        {"n_noise": -1},
        {"rho_proxy": 1.0},
        {"rho_s_dup": -1.0},
        {"n_causal": 2, "weights": {"X1": 1.0}},
    ],
)
def test_invalid_spec_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ScaledSCMSpec(**kwargs)


def test_invalid_generation_params() -> None:
    with pytest.raises(ValueError, match="rho"):
        generate_scaled_scm(rho=1.0)
    with pytest.raises(ValueError, match="positive"):
        generate_scaled_scm(n=0)


def test_default_causal_weights() -> None:
    w = default_causal_weights(4)
    assert list(w) == ["X1", "X2", "X3", "X4"]
    assert w["X1"] == 1.5 and w["X2"] == -1.0 and w["X3"] > 0 > w["X4"]


def test_environments_and_train_size() -> None:
    spec = ScaledSCMSpec(n_causal=3, n_proxy=1, n_spurious=2, n_noise=4)
    train, envs = generate_scaled_environments(spec, n=120, n_seeds=2, train_n=300)
    assert len(train) == 300 and list(train.columns) == spec.features + ["Y"]
    assert len(envs) == 6 * 2 * 120
    assert envs.groupby("ambiente")["seed"].nunique().eq(2).all()


def test_size_grid_writes_loadable_archives(tmp_path: Path) -> None:
    grid = generate_size_grid(
        output_path=tmp_path,
        specs=[ScaledSCMSpec(n_causal=2, n_proxy=0, n_spurious=1, n_noise=1), ScaledSCMSpec()],
        row_sizes=[60, 120],
        reference_n=90,
        n_seeds=1,
    )
    assert set(grid) == {"cols4_n90", "cols6_n90", "cols6_n60", "cols6_n120"}
    for name, (train, envs) in grid.items():
        train_disk, envs_disk = load_copula_environments(tmp_path / f"{name}.zip")
        assert train_disk.shape == train.shape
        assert len(envs_disk) == len(envs)
        np.testing.assert_allclose(train_disk.to_numpy(), train.to_numpy())
