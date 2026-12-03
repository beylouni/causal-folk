"""Tests for the Gaussian Copula + Cholesky SCM (prototype v2), multi-column perturbations,
v2 counterfactuals, and 6-feature exact SHAP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shap
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression

from causal_foundations import (
    AMBIENTES_V2,
    COPULA_SCM_CAUSAL_PARENTS,
    COPULA_SCM_FEATURES,
    build_copula_covariance,
    compute_shap_values,
    copula_counterfactual,
    copula_covariance_determinant,
    copula_interventional_probability,
    generate_copula_environments,
    generate_copula_scm,
    load_copula_environments,
    logistic_scm_probability,
    perturb_feature,
    perturb_features,
    shap_credit_dilution,
    shap_group_fractions,
    shap_importance,
    validate_covariance_matrix,
)


def _wald_pvalues_logit(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Exact unpenalized MLE logistic regression Wald two-sided p-values."""
    X = np.column_stack([np.ones(len(df)), df[cols].to_numpy(dtype=float)])
    y = df["Y"].to_numpy(dtype=float)

    def nll(beta: np.ndarray) -> float:
        eta = X @ beta
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    def grad(beta: np.ndarray) -> np.ndarray:
        p = stats.logistic.cdf(X @ beta)
        return X.T @ (p - y)

    def hess(beta: np.ndarray) -> np.ndarray:
        p = stats.logistic.cdf(X @ beta)
        return X.T @ ((p * (1.0 - p))[:, None] * X)

    res = optimize.minimize(nll, np.zeros(X.shape[1]), jac=grad, hess=hess, method="Newton-CG")
    cov = np.linalg.inv(hess(res.x))
    z = res.x / np.sqrt(np.diag(cov))
    pvals = 2.0 * stats.norm.sf(np.abs(z))
    return pd.Series(pvals[1:], index=cols)


def test_build_copula_covariance_positive_definite_and_determinant() -> None:
    """Sigma_e is symmetric, strictly PD, and matches its analytical determinant across rhos."""
    for rho in AMBIENTES_V2.values():
        sigma = build_copula_covariance(rho=rho, rho_proxy=0.75, rho_s_dup=0.70)
        assert sigma.shape == (7, 7)
        np.testing.assert_allclose(sigma, sigma.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(sigma), 1.0)
        assert np.all(np.linalg.eigvalsh(sigma) > 0.0)

        expected_det = copula_covariance_determinant(rho=rho, rho_proxy=0.75, rho_s_dup=0.70)
        np.testing.assert_allclose(np.linalg.det(sigma), expected_det, rtol=1e-10)
        assert expected_det > 0.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"rho": 1.0}, "rho"),
        ({"rho": -1.0}, "rho"),
        ({"rho": 1.2}, "rho"),
        ({"rho": np.nan}, "rho"),
        ({"rho": 0.5, "rho_proxy": 1.0}, "rho_proxy"),
        ({"rho": 0.5, "rho_s_dup": -1.0}, "rho_s_dup"),
    ],
)
def test_build_copula_covariance_rejects_invalid_parameters(
    kwargs: dict[str, float],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_copula_covariance(**kwargs)


def test_validate_covariance_matrix_errors() -> None:
    with pytest.raises(ValueError, match="square"):
        validate_covariance_matrix(np.ones((2, 3)))

    with pytest.raises(ValueError, match="non-finite"):
        validate_covariance_matrix(np.array([[1.0, np.nan], [np.nan, 1.0]]))

    with pytest.raises(ValueError, match="symmetric"):
        validate_covariance_matrix(np.array([[1.0, 0.4], [0.2, 1.0]]))

    singular = np.array([[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="positive definite"):
        validate_covariance_matrix(singular)


def test_copula_scm_statistical_properties_and_collider_bias() -> None:
    """Verify correlations, class balance, conditional independence, and collider bias."""
    df = generate_copula_scm(n=12_000, rho=0.80, rho_proxy=0.75, rho_s_dup=0.70, seed=42)
    assert list(df.columns) == COPULA_SCM_FEATURES + ["Y"]

    # Class balance and marginal independences
    assert abs(df.Y.mean() - 0.5) < 0.02
    assert abs(df.X1.corr(df.X2)) < 0.03
    assert abs(df.Z.corr(df.Y)) < 0.03
    assert abs(df.S1.corr(df.X1)) < 0.03

    # Cholesky correlations and controlled S1-Y association
    assert abs(df.X1.corr(df.P) - 0.75) < 0.02
    assert abs(df.S1.corr(df.S2) - 0.70) < 0.02
    assert 0.40 < df.S1.corr(df.Y) < 0.50

    # Conditional independences: P _|_ Y | (X1, X2) and S2 _|_ Y | (X1, X2, S1)
    pvals_p = _wald_pvalues_logit(df, ["X1", "X2", "P"])
    assert pvals_p["X1"] < 1e-20
    assert pvals_p["X2"] < 1e-20
    assert pvals_p["P"] > 0.05

    pvals_s2 = _wald_pvalues_logit(df, ["X1", "X2", "S1", "S2"])
    assert pvals_s2["S1"] < 1e-20
    assert pvals_s2["S2"] > 0.05

    # Collider bias at Y (X1 -> Y <- U -> S1):
    # Conditioning on Y induces negative corr(S1, X1 | Y) for rho > 0 and positive for rho < 0.
    cond_pos = float(np.mean([g.S1.corr(g.X1) for _, g in df.groupby("Y")]))
    assert cond_pos < -0.20

    df_neg = generate_copula_scm(n=8_000, rho=-0.80, seed=42)
    cond_neg = float(np.mean([g.S1.corr(g.X1) for _, g in df_neg.groupby("Y")]))
    assert cond_neg > 0.20

    df_null = generate_copula_scm(n=8_000, rho=0.0, seed=42)
    cond_null = float(np.mean([g.S1.corr(g.X1) for _, g in df_null.groupby("Y")]))
    assert abs(cond_null) < 0.04


def test_copula_scm_ablations_preserve_core_realization() -> None:
    """Omitting P or S2 keeps the exact same X1, X2, S1, Z, Y realization for the given seed."""
    full = generate_copula_scm(n=300, rho=0.5, seed=7)
    no_p = generate_copula_scm(n=300, rho=0.5, include_proxy=False, seed=7)
    no_s2 = generate_copula_scm(n=300, rho=0.5, include_s2=False, seed=7)

    assert "P" not in no_p.columns
    assert "S2" not in no_s2.columns
    pd.testing.assert_frame_equal(
        full[["X1", "X2", "S1", "Z", "Y"]], no_p[["X1", "X2", "S1", "Z", "Y"]]
    )
    pd.testing.assert_frame_equal(full[["X1", "X2", "P", "S1", "Z", "Y"]], no_s2)


PROTOTYPE_V2_ZIP = Path(__file__).resolve().parents[1] / "data" / "prototype" / "dados_scm_v2.zip"


def test_load_generated_prototype_v2_archive() -> None:
    """Verify the generated data/prototype/dados_scm_v2.zip matches the v2 specification."""
    train, envs = load_copula_environments(PROTOTYPE_V2_ZIP)
    assert list(train.columns) == COPULA_SCM_FEATURES + ["Y"]
    assert len(train) == 2000
    assert len(envs) == 6 * 5 * 2000
    assert envs["ambiente"].nunique() == 6
    assert envs.groupby("ambiente")["seed"].nunique().eq(5).all()
    assert sorted(envs["rho"].unique()) == sorted(AMBIENTES_V2.values())


def test_generate_and_load_copula_environments(tmp_path: Path) -> None:
    zip_path = tmp_path / "dados_scm_v2.zip"
    dir_path = tmp_path / "dados_scm_v2_dir"

    train_mem, envs_mem = generate_copula_environments(n=120, n_seeds=2, output_path=zip_path)
    generate_copula_environments(n=120, n_seeds=2, output_path=dir_path)

    for source in (zip_path, dir_path):
        train, envs = load_copula_environments(source)
        assert list(train.columns) == COPULA_SCM_FEATURES + ["Y"]
        assert len(train) == 120
        assert envs["ambiente"].nunique() == 6
        assert envs.groupby("ambiente")["seed"].nunique().eq(2).all()
        assert sorted(envs["rho"].unique()) == sorted(AMBIENTES_V2.values())
        np.testing.assert_allclose(train.to_numpy(), train_mem.to_numpy())
        assert len(envs) == len(envs_mem)


def test_perturb_features_single_vs_joint_collinear_spurious() -> None:
    df = generate_copula_scm(n=2000, rho=0.80, seed=10)
    X = df[COPULA_SCM_FEATURES]
    model = LogisticRegression().fit(X, df.Y)

    # Single-column backward compatibility
    single_a = perturb_feature(X, "S1", "negate")
    single_b = perturb_features(X, ["S1"], "negate")
    pd.testing.assert_frame_equal(single_a, single_b)
    pd.testing.assert_series_equal(single_a["S2"], X["S2"])

    # Perturbing only S1 leaves S2 correlated with Y; joint ["S1", "S2"] breaks both
    perm_s1 = perturb_features(X, "S1", "permute", random_state=42)
    perm_both = perturb_features(X, ["S1", "S2"], "permute", random_state=42)
    assert abs(perm_s1["S1"].corr(df.Y)) < 0.06
    assert perm_s1["S2"].corr(df.Y) > 0.25
    assert abs(perm_both["S1"].corr(df.Y)) < 0.06
    assert abs(perm_both["S2"].corr(df.Y)) < 0.06
    # Joint row permutation preserves within-block correlation corr(S1, S2)
    np.testing.assert_allclose(perm_both["S1"].corr(perm_both["S2"]), X["S1"].corr(X["S2"]))

    # When credit is shared across collinear features (e.g. L2 shrinkage), negating ["S1", "S2"]
    # hurts accuracy strictly more than negating S1 alone.
    shared_model = LogisticRegression(C=0.02).fit(X, df.Y)
    neg_s1 = perturb_feature(X, "S1", "negate")
    neg_both = perturb_feature(X, ["S1", "S2"], "negate")
    np.testing.assert_allclose(neg_both[["S1", "S2"]], -X[["S1", "S2"]])
    pd.testing.assert_frame_equal(neg_both.drop(columns=["S1", "S2"]), X.drop(columns=["S1", "S2"]))
    acc_orig = float(np.mean(model.predict(X) == df.Y))
    acc_s1 = float(np.mean(shared_model.predict(neg_s1) == df.Y))
    acc_both = float(np.mean(shared_model.predict(neg_both) == df.Y))
    assert acc_both < acc_s1 < acc_orig

    # Scale, shift, constant, noise on multiple columns
    scaled = perturb_features(X, ["S1", "S2"], "scale", 0.5)
    np.testing.assert_allclose(scaled[["S1", "S2"]], 0.5 * X[["S1", "S2"]])
    shifted = perturb_features(X, ["S1", "S2"], "shift", -1.5)
    np.testing.assert_allclose(shifted[["S1", "S2"]], X[["S1", "S2"]] - 1.5)
    zeroed = perturb_features(X, ["S1", "S2"], "constant", 0.0)
    assert (zeroed[["S1", "S2"]] == 0.0).all().all()
    noisy = perturb_features(X, ["S1", "S2"], "noise", 2.0, random_state=0)
    assert noisy["S1"].std() > X["S1"].std()

    with pytest.raises(ValueError, match="At least one"):
        perturb_features(X, [], "negate")
    with pytest.raises(KeyError):
        perturb_features(X, ["S1", "MISSING"], "negate")


def test_copula_counterfactual_and_interventional_curves() -> None:
    df = generate_copula_scm(n=4000, rho=0.80, seed=21)

    # 1) Consistency: empty intervention keeps the factual world unchanged
    same = copula_counterfactual(df, interventions={}, rho=0.80)
    pd.testing.assert_frame_equal(same, df)

    # 2) Intervention on X1: P, S1, S2, Z stay strictly fixed (NOT descendants of X1 or Y!)
    cf_x1 = copula_counterfactual(df, interventions={"X1": 0.75}, rho=0.80, random_state=42)
    for fixed_col in ("X2", "P", "S1", "S2", "Z"):
        pd.testing.assert_series_equal(cf_x1[fixed_col], df[fixed_col])
    expected_mean = copula_interventional_probability(df, {"X1": 0.75}).mean()
    assert abs(cf_x1.Y.mean() - expected_mean) < 0.025

    # Extreme intervention on X1 flips Y -> 1 while keeping S1, S2, P unchanged
    cf_ext = copula_counterfactual(df, interventions={"X1": 12.0}, rho=0.80)
    assert (cf_ext.Y == 1).all()
    pd.testing.assert_series_equal(cf_ext.S1, df.S1)
    pd.testing.assert_series_equal(cf_ext.P, df.P)

    # 3) Spurious interventions do(S1 = s) and do(S1 = s, S2 = s): true Y does NOT change,
    # and the true interventional curve is flat around 0.5 across all s
    cf_s1 = copula_counterfactual(df, interventions={"S1": -3.0}, rho=0.80)
    pd.testing.assert_series_equal(cf_s1.Y, df.Y)
    assert (cf_s1.S1 == -3.0).all()
    pd.testing.assert_series_equal(cf_s1.S2, df.S2)

    cf_s12 = copula_counterfactual(df, interventions={"S1": 2.5, "S2": 2.5}, rho=0.80)
    pd.testing.assert_series_equal(cf_s12.Y, df.Y)

    s_grid = np.linspace(-3.0, 3.0, 7)
    curve_s12 = [copula_interventional_probability(df, {"S1": s, "S2": s}).mean() for s in s_grid]
    np.testing.assert_allclose(curve_s12, curve_s12[0], atol=1e-12)
    assert abs(curve_s12[0] - 0.5) < 0.02

    # 4) Individual causal effect do(X1 = X1 + 1) is strictly positive on every row
    dp = copula_interventional_probability(
        df, {"X1": df.X1.to_numpy() + 1.0}
    ) - logistic_scm_probability(df)
    assert (dp > 0.0).all()

    with pytest.raises(ValueError, match="Y"):
        copula_counterfactual(df, interventions={"Y": 1})


def test_compute_shap_values_6_features_and_attribution_helpers() -> None:
    """Exact SHAP with 6 features (64 coalitions) matches shap.ExactExplainer."""
    df = generate_copula_scm(n=500, rho=0.80, seed=99)
    X = df[COPULA_SCM_FEATURES]
    model = LogisticRegression().fit(X, df.Y)
    X_explain, background = X.iloc[:18], X.iloc[200:225]

    ours = compute_shap_values(
        model,
        X_explain,
        background,
        n_background=len(background),
        batch_size=7,
    )

    def f(data: np.ndarray) -> np.ndarray:
        return model.predict_proba(pd.DataFrame(data, columns=X.columns))[:, 1]

    masker = shap.maskers.Independent(background, max_samples=len(background))
    reference = shap.ExactExplainer(f, masker)(X_explain)

    np.testing.assert_allclose(ours.values, reference.values, atol=1e-8)
    np.testing.assert_allclose(ours.base_values, reference.base_values, atol=1e-8)

    imp = shap_importance(ours)
    groups = {
        "causas": COPULA_SCM_CAUSAL_PARENTS,
        "proxy": ["P"],
        "espurias": ["S1", "S2"],
        "ruido": ["Z"],
    }
    fractions = shap_group_fractions(imp, groups)
    np.testing.assert_allclose(fractions.sum(), 1.0, atol=1e-12)
    assert fractions["ruido"] < 0.05

    dilution_p = shap_credit_dilution(imp, "X1", "P")
    dilution_s2 = shap_credit_dilution(imp, "S1", "S2")
    assert 0.0 <= dilution_p < 0.35
    assert 0.0 <= dilution_s2 < 0.35
