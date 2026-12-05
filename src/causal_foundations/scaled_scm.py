"""Gerador de SCM com número configurável de colunas e linhas (extensão do SCM v2).

Mantém a mesma lógica causal do SCM v2 (``copula_scm.py``), sem *reverse causation*
(nenhuma coluna espúria é descendente de ``Y``), mas permite variar a quantidade de
atributos de cada papel:

- ``X1..Xk``  causas reais de ``Y`` (``logit = sum(w_i * X_i)``, ruído logístico).
- ``P1..Pm``  proxies colineares das causas (``corr(X_j, P_i) = rho_proxy``);
              ``P_i`` é filho do mesmo ``C`` de ``X_{i mod k}``, logo ``P _|_ Y | Pa(Y)``.
- ``S1..Sq``  espúrios: ``S1 <- U -> Y`` com ``corr(z_eps, S1) = rho`` (confundimento
              latente, igual ao v2) e ``S_j`` (j >= 2) duplicatas colineares de ``S1``
              com ``corr(S1, S_j) = rho_s_dup`` e ``S_j _|_ eps_Y | S1``.
- ``Z1..Zr``  ruído independente (controle negativo).

Com ``n_causal=2, n_proxy=1, n_spurious=2, n_noise=1`` o resultado tem as mesmas
colunas do v2 (``X1, X2, P1, S1, S2, Z1``), mas com nomes numerados.
"""

from __future__ import annotations

import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Pesos do v2 para X1 e X2; causas extras alternam o sinal com magnitude menor.
_BASE_WEIGHTS = (1.5, -1.0)
_EXTRA_WEIGHT = 0.6

SCALED_TRAIN_FILE = "treino_forte_seed999.csv"

# Ambientes padrão (mesmos rho do v2).
SCALED_ENVIRONMENTS: dict[str, float] = {
    "forte": 0.80,
    "médio": 0.50,
    "fraco": 0.25,
    "nulo": 0.00,
    "invertido fraco": -0.50,
    "invertido": -0.80,
}


def _check_corr(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or abs(val) >= 1.0:
        raise ValueError(f"Parameter '{name}' must be strictly in (-1, 1); got {value!r}.")
    return val


def default_causal_weights(n_causal: int) -> dict[str, float]:
    """Pesos estruturais ``{X1: 1.5, X2: -1.0, X3: +0.6, X4: -0.6, ...}``."""
    if n_causal < 1:
        raise ValueError(f"'n_causal' must be >= 1; got {n_causal}.")
    weights: dict[str, float] = {}
    for i in range(n_causal):
        if i < len(_BASE_WEIGHTS):
            weights[f"X{i + 1}"] = _BASE_WEIGHTS[i]
        else:
            weights[f"X{i + 1}"] = _EXTRA_WEIGHT * (-1.0) ** i
    return weights


@dataclass(frozen=True)
class ScaledSCMSpec:
    """Descreve o tamanho (nº de colunas por papel) e o gabarito causal de um SCM."""

    n_causal: int = 2
    n_proxy: int = 1
    n_spurious: int = 2
    n_noise: int = 1
    rho_proxy: float = 0.75
    rho_s_dup: float = 0.70
    weights: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.n_causal < 1:
            raise ValueError(f"'n_causal' must be >= 1; got {self.n_causal}.")
        if self.n_spurious < 1:
            raise ValueError(f"'n_spurious' must be >= 1; got {self.n_spurious}.")
        for name in ("n_proxy", "n_noise"):
            if getattr(self, name) < 0:
                raise ValueError(f"'{name}' must be >= 0; got {getattr(self, name)}.")
        _check_corr("rho_proxy", self.rho_proxy)
        _check_corr("rho_s_dup", self.rho_s_dup)
        weights = dict(self.weights) if self.weights else default_causal_weights(self.n_causal)
        if set(weights) != set(self.causal):
            raise ValueError(f"'weights' keys must be exactly {self.causal}; got {sorted(weights)}.")
        object.__setattr__(self, "weights", weights)

    @property
    def causal(self) -> list[str]:
        return [f"X{i + 1}" for i in range(self.n_causal)]

    @property
    def proxy(self) -> list[str]:
        return [f"P{i + 1}" for i in range(self.n_proxy)]

    @property
    def spurious(self) -> list[str]:
        return [f"S{i + 1}" for i in range(self.n_spurious)]

    @property
    def noise(self) -> list[str]:
        return [f"Z{i + 1}" for i in range(self.n_noise)]

    @property
    def features(self) -> list[str]:
        return self.causal + self.proxy + self.spurious + self.noise

    @property
    def n_features(self) -> int:
        return len(self.features)

    @property
    def groups(self) -> dict[str, list[str]]:
        """Grupos semânticos no formato usado por ``shap_group_fractions``."""
        return {
            "causas": self.causal,
            "proxy": self.proxy,
            "espurias": self.spurious,
            "ruido": self.noise,
        }

    @property
    def tag(self) -> str:
        return f"c{self.n_causal}p{self.n_proxy}s{self.n_spurious}z{self.n_noise}"


def generate_scaled_scm(
    spec: ScaledSCMSpec | None = None,
    n: int = 2000,
    rho: float = 0.80,
    seed: int = 42,
) -> pd.DataFrame:
    """Amostra ``n`` linhas do SCM descrito por ``spec`` no ambiente ``rho``.

    Parameters
    ----------
    spec : ScaledSCMSpec, optional
        Nº de colunas por papel e parâmetros de colinearidade (padrão: equivalente ao v2).
    n : int
        Número de linhas.
    rho : float
        ``corr(z_eps, S1)``: força do confundimento espúrio no ambiente, em ``(-1, 1)``.
    seed : int
        Semente de ``np.random.default_rng``.

    Returns
    -------
    pd.DataFrame
        Colunas ``spec.features`` + ``Y``.
    """
    spec = ScaledSCMSpec() if spec is None else spec
    if n <= 0:
        raise ValueError(f"Sample size 'n' must be positive; got {n}.")
    rho = _check_corr("rho", rho)

    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {}

    # Causas reais: raízes N(0, 1) independentes.
    for col in spec.causal:
        data[col] = rng.standard_normal(n)

    # Proxies: P_i = r * X_{i mod k} + sqrt(1 - r^2) * e  =>  corr = rho_proxy.
    for i, col in enumerate(spec.proxy):
        parent = data[spec.causal[i % spec.n_causal]]
        data[col] = spec.rho_proxy * parent + np.sqrt(1 - spec.rho_proxy**2) * rng.standard_normal(n)

    # Ruído do alvo e espúrios (confundimento latente, nada descende de Y).
    z_eps = rng.standard_normal(n)
    s1 = rho * z_eps + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    data[spec.spurious[0]] = s1
    for col in spec.spurious[1:]:
        data[col] = spec.rho_s_dup * s1 + np.sqrt(1 - spec.rho_s_dup**2) * rng.standard_normal(n)

    for col in spec.noise:
        data[col] = rng.standard_normal(n)

    # Alvo: Y = 1[w . Pa(Y) + eps_Y > 0],  eps_Y = logit(Phi(z_eps)) ~ Logistic(0, 1).
    u = np.clip(stats.norm.cdf(z_eps), 1e-12, 1 - 1e-12)
    eps_y = np.log(u / (1 - u))
    logit = sum(w * data[col] for col, w in spec.weights.items())
    y = (logit + eps_y > 0).astype(int)

    frame = pd.DataFrame({col: data[col] for col in spec.features})
    frame["Y"] = y
    return frame


def scaled_scm_probability(df: pd.DataFrame, spec: ScaledSCMSpec) -> pd.Series:
    """Probabilidade causal verdadeira ``P(Y=1 | Pa(Y)) = sigmoid(w . Pa(Y))``."""
    logit = sum(w * df[col].to_numpy(dtype=float) for col, w in spec.weights.items())
    return pd.Series(1.0 / (1.0 + np.exp(-logit)), index=df.index, name="p_true")


def generate_scaled_environments(
    spec: ScaledSCMSpec | None = None,
    n: int = 2000,
    environments: Mapping[str, float] | None = None,
    n_seeds: int = 5,
    train_rho: float = 0.80,
    train_n: int | None = None,
    train_seed: int = 999,
    base_seed: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Treino (``train_rho``) + ambientes de teste, no mesmo formato do v2.

    ``train_n`` permite variar só o tamanho do contexto (nº de linhas de treino) mantendo
    ``n`` linhas por conjunto de teste. Os testes ganham as colunas ``ambiente``, ``rho``
    e ``seed``.
    """
    spec = ScaledSCMSpec() if spec is None else spec
    env_map = SCALED_ENVIRONMENTS if environments is None else dict(environments)
    train = generate_scaled_scm(spec, n=n if train_n is None else train_n, rho=train_rho,
                                seed=train_seed)

    frames = []
    for env_idx, (env_name, rho_val) in enumerate(env_map.items()):
        for seed_idx in range(n_seeds):
            frames.append(
                generate_scaled_scm(
                    spec, n=n, rho=rho_val, seed=base_seed + 10 * env_idx + seed_idx
                ).assign(ambiente=env_name, rho=float(rho_val), seed=seed_idx)
            )
    return train, pd.concat(frames, ignore_index=True)


# Grade padrão: varia colunas (com linhas fixas) e linhas (com colunas fixas).
# Até 10 colunas o SHAP exato (2**d coalizões) ainda é viável; acima disso, só desempenho/contrafactuais.
SIZE_GRID_COLUMNS: list[ScaledSCMSpec] = [
    ScaledSCMSpec(n_causal=2, n_proxy=0, n_spurious=1, n_noise=1),  #  4 colunas
    ScaledSCMSpec(n_causal=2, n_proxy=1, n_spurious=2, n_noise=1),  #  6 colunas (= v2)
    ScaledSCMSpec(n_causal=3, n_proxy=2, n_spurious=2, n_noise=3),  # 10 colunas
    ScaledSCMSpec(n_causal=5, n_proxy=5, n_spurious=3, n_noise=7),  # 20 colunas
    ScaledSCMSpec(n_causal=8, n_proxy=8, n_spurious=4, n_noise=20),  # 40 colunas
]
SIZE_GRID_ROWS: Sequence[int] = (200, 500, 1000, 2000, 5000)


def generate_size_grid(
    output_path: str | Path | None = None,
    specs: Sequence[ScaledSCMSpec] | None = None,
    row_sizes: Sequence[int] | None = None,
    reference_spec: ScaledSCMSpec | None = None,
    reference_n: int = 2000,
    n_seeds: int = 5,
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Gera os datasets da grade de tamanhos; opcionalmente salva um zip por configuração.

    Duas varreduras (uma dimensão por vez):
    - **colunas**: cada ``spec`` em ``specs`` com ``reference_n`` linhas;
    - **linhas**: ``reference_spec`` (padrão = v2) com cada ``n`` em ``row_sizes``
      (o tamanho vale para treino *e* teste).

    Returns
    -------
    dict
        ``{nome: (treino, ambientes)}``, com nome ``cols{d}_n{n}``.
    """
    specs = SIZE_GRID_COLUMNS if specs is None else list(specs)
    row_sizes = SIZE_GRID_ROWS if row_sizes is None else list(row_sizes)
    reference_spec = ScaledSCMSpec() if reference_spec is None else reference_spec

    jobs: dict[str, tuple[ScaledSCMSpec, int]] = {}
    for spec in specs:
        jobs[f"cols{spec.n_features}_n{reference_n}"] = (spec, reference_n)
    for n_rows in row_sizes:
        jobs.setdefault(f"cols{reference_spec.n_features}_n{n_rows}", (reference_spec, n_rows))

    out_dir = None if output_path is None else Path(output_path)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for name, (spec, n_rows) in jobs.items():
        train, envs = generate_scaled_environments(spec, n=n_rows, n_seeds=n_seeds)
        result[name] = (train, envs)
        if out_dir is not None:
            with zipfile.ZipFile(out_dir / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(f"{name}/{SCALED_TRAIN_FILE}", train.to_csv(index=False))
                for (amb, seed), grp in envs.groupby(["ambiente", "seed"], sort=False):
                    fname = f"{str(amb).replace(' ', '_')}_seed{seed}.csv"
                    archive.writestr(f"{name}/{fname}", grp.to_csv(index=False))
    return result
