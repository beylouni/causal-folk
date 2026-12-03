O notebook contém a geração dos dados e a demonstração dos testes com uma regressão logística.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `scm_geracao_dados.ipynb` | geração dos dados com SCM, testes estatísticos e demonstração com regressão logística |
| `dados_scm/` | conjuntos gerados pelo notebook (CSV), criados ao executar a última célula |

## Como executar

```bash
pip install numpy pandas scipy scikit-learn statsmodels matplotlib jupyter
jupyter notebook scm_geracao_dados.ipynb
```

## O SCM usado

Grafo causal: `X1 → Y ← X2`, `Y → S`, e `Z` isolado.

As variáveis são geradas nesta ordem (causas antes dos efeitos):

| Variável | Papel | Equação |
|---|---|---|
| `X1` | causa real | `X1 = ε₁`, com `ε₁ ~ N(0,1)` |
| `X2` | causa real | `X2 = ε₂`, com `ε₂ ~ N(0,1)` |
| `Z` | ruído (controle negativo) | `Z = ε_Z`, com `ε_Z ~ N(0,1)` |
| `Y` | alvo binário | `Y = 1` se `1,5·X1 − 1,0·X2 + ε_Y > 0`, com `ε_Y ~ Logística(0,1)` |
| `S` | espúrio | `S = α·(2Y − 1) + ε_S`, com `ε_S ~ N(0,1)` |


## Ambientes gerados

| Ambiente | α | S em relação a Y | Correlação S–Y esperada |
|---|---|---|---|
| forte | 2,0 | quase entrega Y | +0,89 |
| médio | 1,0 | separação moderada | +0,71 |
| fraco | 0,5 | separação fraca | +0,45 |
| nulo | 0,0 | ruído puro | 0 |
| invertido fraco | −1,0 | relação invertida | −0,71 |
| invertido | −2,0 | totalmente invertida | −0,89 |

Cada ambiente tem **2000 amostras** e é gerado com **5 seeds** (30 conjuntos no total). Há ainda um conjunto de treino separado (α = 2, seed 999).

## Próxima etapa (v1)

O notebook `notebooks/02_prototipo_tabpfn_shap.ipynb` carrega estes conjuntos direto do zip
(`load_prototype_environments`), "treina" o TabPFN, testa o modelo mexendo em `S` e calcula SHAP.

---

## SCM v2 — Cópula Gaussiana + Cholesky

Preservando integralmente a v1 (`scm_geracao_dados.ipynb` e `dados_scm.zip`), a **v2** substitui o vazamento direto `Y → S` ($r \approx 0{,}89$) por confundimento latente moderado (`S1 ← U → Y` via Cópula Gaussiana) e multicolinearidade controlada via decomposição de Cholesky (`X1 ← C → P` e `S1 ↔ S2`).

| Arquivo | Conteúdo |
|---|---|
| `scm_v2_copula_cholesky.ipynb` | geração e validação estatística do SCM v2 (Cópula Gaussiana + Cholesky, independências condicionais, viés de colisor, ANOVA de invariância e benchmark logístico) |
| `dados_scm_v2.zip` | conjunto de treino (`forte`, `ρ = 0,80`, `seed 999`) + 6 ambientes × 5 seeds (`2.000` linhas cada), carregados via `load_copula_environments` |

### Grafo causal e variáveis da v2

Grafo causal: `X1 → Y ← X2`, `X1 ← C → P`, `S1 ← U → Y`, `S1 ↔ S2`, e `Z` isolado.
Equação estrutural de `Y` idêntica à v1: $P(Y = 1 \mid do(X_1, X_2)) = \sigma(1{,}5\,X_1 - 1{,}0\,X_2)$.

| Variável | Papel | Parâmetro na matriz latente $\Sigma_e$ |
|---|---|---|
| `X1`, `X2` | causas reais | $\mathcal{N}(0,1)$ independentes |
| `P` | proxy redundante de `X1` | $\text{corr}(X_1, P) = \rho_{\text{proxy}} = 0{,}75$ (constante) |
| `S1` | espúrio confundido com `Y` | $\text{corr}(z_\varepsilon, S_1) = \rho_e \in \{-0{,}80, -0{,}50, 0{,}00, 0{,}25, 0{,}50, 0{,}80\}$ |
| `S2` | espúrio colinear a `S1` | $\text{corr}(S_1, S_2) = \rho_{s\_dup} = 0{,}70$, $\text{corr}(z_\varepsilon, S_2) = \rho_e \cdot \rho_{s\_dup}$ |
| `Z` | controle negativo | $\mathcal{N}(0,1)$ independente |

Experimentos com TabPFN + SHAP ($2^6 = 64$ coalizões) + contrafactuais v2: `notebooks/03_prototipo_v2_tabpfn_shap.ipynb`.
