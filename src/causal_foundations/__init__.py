"""CausalFoundations: Investigating Causal Alignment in Tabular Foundation Models."""

from causal_foundations.copula_scm import (
    AMBIENTES_V2,
    COPULA_LATENT_ORDER,
    COPULA_SCM_CAUSAL_PARENTS,
    COPULA_SCM_FEATURES,
    COPULA_SCM_SPURIOUS,
    COPULA_SCM_TARGET,
    build_copula_covariance,
    copula_counterfactual,
    copula_covariance_determinant,
    copula_interventional_probability,
    generate_copula_environments,
    generate_copula_scm,
    validate_covariance_matrix,
)
from causal_foundations.data import (
    load_acs_data,
    load_copula_environments,
    load_prototype_environments,
)
from causal_foundations.interpretability import (
    causal_precision_at_k,
    compute_shap_values,
    shap_credit_dilution,
    shap_group_fractions,
    shap_importance,
)
from causal_foundations.models import get_baseline_classifiers, get_tabpfn_classifier
from causal_foundations.scaled_scm import (
    SCALED_ENVIRONMENTS,
    SIZE_GRID_COLUMNS,
    SIZE_GRID_ROWS,
    ScaledSCMSpec,
    default_causal_weights,
    generate_scaled_environments,
    generate_scaled_scm,
    generate_size_grid,
    scaled_scm_probability,
)
from causal_foundations.scm import (
    generate_synthetic_target,
    inject_spurious_shortcut,
    logistic_scm_probability,
    perturb_feature,
    perturb_features,
    prototype_counterfactual,
)

__version__ = "0.1.0"

__all__ = [
    "AMBIENTES_V2",
    "COPULA_LATENT_ORDER",
    "COPULA_SCM_CAUSAL_PARENTS",
    "COPULA_SCM_FEATURES",
    "COPULA_SCM_SPURIOUS",
    "COPULA_SCM_TARGET",
    "build_copula_covariance",
    "causal_precision_at_k",
    "compute_shap_values",
    "copula_counterfactual",
    "copula_covariance_determinant",
    "copula_interventional_probability",
    "generate_copula_environments",
    "generate_copula_scm",
    "generate_synthetic_target",
    "get_baseline_classifiers",
    "get_tabpfn_classifier",
    "inject_spurious_shortcut",
    "load_acs_data",
    "load_copula_environments",
    "load_prototype_environments",
    "logistic_scm_probability",
    "perturb_feature",
    "perturb_features",
    "prototype_counterfactual",
    "shap_credit_dilution",
    "shap_group_fractions",
    "shap_importance",
    "validate_covariance_matrix",
    "SCALED_ENVIRONMENTS",
    "SIZE_GRID_COLUMNS",
    "SIZE_GRID_ROWS",
    "ScaledSCMSpec",
    "default_causal_weights",
    "generate_scaled_environments",
    "generate_scaled_scm",
    "generate_size_grid",
    "scaled_scm_probability",
]
