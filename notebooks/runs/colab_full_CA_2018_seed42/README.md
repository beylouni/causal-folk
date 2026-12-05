# Executed Colab run: Folktables v2

The executed notebook is preserved byte-for-byte from the supplied Colab download.
This snapshot records what actually ran, including its embedded implementation and saved outputs.
`provenance.json` records the notebook SHA-256 and embedded source hashes.

## Run it yourself

1. Upload the clean [Colab notebook](../../05_folktables_v2_colab_full.ipynb) to
   Google Colab and select a GPU runtime. The full profile requires CUDA; this
   run used an NVIDIA L4. Use the executed notebook in this folder to inspect
   the original saved results.
2. Accept the TabPFN v3.5 license in your Prior Labs account. Add your own
   `TABPFN_TOKEN` to Colab Secrets and allow notebook access, or use the notebook's
   hidden token prompt.
3. Run the cells from the beginning. If installation requests a session restart,
   restart and execute from the beginning again. Authorize Google Drive when prompted.
4. The notebook downloads ACS data and model weights and writes new results to
   your Drive. Use a different `RUN_NAME` to preserve existing results, or select
   `RUN_PROFILE="quick"` for a smaller initial check.

Both notebooks embed all experiment helpers: no repository clone, project source ZIP,
local Python environment or additional repository files are required. Internet,
TabPFN access and sufficient GPU runtime are required. Saved outputs describe the
original execution; rerunning replaces outputs in your notebook copy.

The clean notebook includes the SHAP numerical fix used during the run: comparison
with a fresh prediction uses absolute tolerance `1e-4` on CUDA/MPS (`1e-5` on CPU),
with zero relative tolerance. It additionally saves per-scenario residual checks
to `shap_additivity_checks.csv` and retains the strict `1e-10` internal coalition
check. The archived executed notebook remains unchanged.

## Configuration and scope

- CA 2018 ACS covariates: age (`AGEP`) and weekly working hours (`WKHP`). The actual
  income target is discarded; the outcome and shortcuts are generated artificially.
- TabPFN v3.5, NVIDIA L4, four ensemble members; 2,000 training observations and
  2,000 test observations per environment, with five test repetitions.
- Training seed 42, training rho 0.8; 100 SHAP observations, background 30, and
  500 counterfactual observations. Context adaptation was disabled.
- All saved code cells completed without recorded exceptions. The executed SHAP
  cell uses an external additivity tolerance of `1e-4`; it does not save individual
  additivity residual diagnostics.

The `*_displayed.csv` files extract the tables embedded in the notebook. Values
are rounded to the four decimal places displayed there. They are **not** the
original full-precision CSVs written to Drive, nor do they contain per-person
predictions. Keep the Drive results ZIP for subsequent statistical analysis.

## Preliminary findings

### Environment shifts (Test A)

| Test rho | TabPFN, all features: AUC | TabPFN, causes only: AUC | Logistic regression, all features: AUC |
|---|---:|---:|---:|
| 0.8 | 0.9481 | 0.8335 | 0.9481 |
| 0.5 | 0.8772 | 0.8335 | 0.8765 |
| 0.25 | 0.8201 | 0.8335 | 0.8190 |
| 0 | 0.7648 | 0.8335 | 0.7633 |
| -0.5 | 0.6594 | 0.8335 | 0.6573 |
| -0.8 | 0.5987 | 0.8335 | 0.5959 |

The full model benefits from the shortcut in the training environment, but its
AUC declines by about 0.35 when the association is reversed. Causes-only inputs
and labels are identical across paired environments, so their fixed performance
is expected by design; this alone does not demonstrate learned causal invariance.
The environment-aware oracle still achieves AUC 0.9396 at rho -0.8: predictive
information remains available, but the fitted model uses the old association.
TabPFN and logistic regression exhibit similar degradation; there is no clear
overall robustness advantage for TabPFN in this run.

### Shortcut perturbations (Test B)

Negating S1 reduces full TabPFN AUC to 0.6243 and changes 41.20% of binary
predictions; negating both shortcuts gives AUC 0.5947 and 42.82% changed predictions.
This supports sensitivity to the shortcut block, predominantly S1.
Shifting both shortcuts by +2 retains AUC 0.9376 but reduces accuracy to 0.5824
and increases log loss to 1.4390. Ranking performance alone would miss this
deterioration in probability quality and threshold-based decisions.

### SHAP

At rho 0.8, the causes account for 62.00% of total mean absolute attribution,
shortcuts 36.73%, and independent noise 1.27%. The ranking is age, S1, hours, S2,
noise. The model uses both causes and shortcuts; it does not ignore the causes.
Shortcut attribution persists under reversal (33.48%), while its combined signed
contribution favors the true class in only 38% of the 100 explained observations,
versus 78% originally. S2 receives only about 6% of shortcut credit.
These are descriptive attributions, not causal effects or percentages of
predictions determined by a feature. Correlated-feature credit is method-dependent.

### Counterfactuals

Holding shortcuts and individual exogenous noise fixed, increasing age by one
year changes full TabPFN probability by +1.73 percentage points on average,
close to the mechanism's marginal probability reference (+1.64 pp).
Increasing working hours by one hour/week gives -2.39 pp versus -1.21 pp in the
reference; causes-only TabPFN gives -3.08 pp and logistic regression -1.20 pp.
The average local age response is close, but the hours response is too steep.
Agreement on one average intervention does not establish causal learning or
correct individual counterfactual predictions. The marginal probability reference
integrates over outcome noise; the paired simulated binary outcomes retain each
person's noise and provide a separate finite-sample comparison.
