# Mg-10Sn (Dataset V1) — Corrosion & Electrochemical Performance ML Pipeline

A reproducible, leakage-aware machine-learning pipeline that predicts the
electrochemical / corrosion response of **Mg-10Sn** anode material from the
experimental conditions recorded in **Dataset V1**
(`Mg10Sn_synthetic_dataset.csv`).

> ⚠️ **Scientific honesty notice.** Dataset V1 is **entirely synthetic**
> (`data_origin == "synthetic"` for all 240 rows). Every metric below describes
> how well a model reproduces the **synthetic data generator** — it is **not**
> evidence of real-world experimental accuracy. The pipeline is designed so that
> it can be re-run on genuine Mg-Sn measurements when they become available.

---

## 1. What the pipeline actually found (Dataset V1 audit)

| Property | Value |
|---|---|
| Rows × columns | 240 × 17 |
| Missing / duplicate rows | 0 / 0 |
| Provenance | 100 % synthetic |
| Alloy | **Mg-10Sn only** (single value) |
| Electrolytes | NaCl, NaOH, KOH (72 each), Solid (24) |
| Concentrations (mol/L) | 0.0, 0.1, 0.3, 0.5, 0.6, 1.0 (3 per electrolyte) |
| Immersion times (h) | 6, 12, 24, 48, 72, 96 |
| Replicates | 4 per condition → **60 unique conditions** |

### Features (predictors) — experimental *conditions only*
`electrolyte` (one-hot), `conc_M`, `immersion_h`, and an engineered
`is_solid` flag (handles the zero-concentration / Solid case without `log(0)`).

### Targets (each modelled independently)
`Icorr_uA_cm2`, `Rp_ohm_cm2`, `mass_loss_g`, `corrosion_rate_mm_yr`,
`degradation_pct` (all **log10**-transformed — positive & skewed) and the signed
voltages `Ecorr_V`, `E_chrono_{1,2,5,10}uA_V` (**never** log-transformed).
Default active set is configurable via `MGSN_TARGETS`.

### Leakage controls (detected automatically, enforced by design)
- `coupon_id` (unique) → excluded (memorisation).
- `degradation_pct` ≡ `mass_loss_g` (|corr| = 1.000) → affine-redundant; kept as
  separate *targets* only, never used as a predictor of each other.
- All electrochemical responses (Faraday / Stern-Geary / chronopotentiometry
  linked) → **never used as features**.
- 4 replicates per condition → **GroupKFold by condition** so replicates never
  span train/test.

### Stated limitations (reported, not worked around)
- Only one alloy → **unseen Sn-composition generalisation cannot be tested**.
- 3 concentrations per electrolyte → concentration extrapolation weakly supported.
- Synthetic data → high R² ≠ experimental validity.

---

## 2. Model architecture

One independent regressor per target, chosen from:
`DummyRegressor` (baseline), `Ridge`, `Poly2+Ridge`, `RandomForest`,
`ExtraTrees`, `GradientBoosting`, `GaussianProcess` (n is small), and
`XGBoost` (optional). Linear/poly/GP get `StandardScaler`; trees do not.

**Model selection uses grouped-CV RMSE in original units (never the test set).**
A complex model is kept only if it beats the simpler ones on that metric.

### Validation strategy
- **Grouped CV** (GroupKFold by condition) → out-of-fold predictions, the
  headline leakage-free metric.
- **Random repeated K-fold** → logged for contrast; explicitly labelled as
  *interpolation only*, NOT unseen-condition generalisation.
- **Condition-based robustness**: extrapolate immersion {72, 96} h; unseen
  mid-concentration; leave-one-electrolyte-out. (Leave-one-electrolyte-out
  gives large negative R² — the honest signal that chemistry extrapolation is
  not supported by this data.)

---

## 3. Installation

```bash
cd mg_sn_ai_v1
python -m venv .venv
# Windows:  .venv\Scripts\activate     |  Linux/Mac:  source .venv/bin/activate
pip install -r requirements.txt
```

Core deps: `numpy pandas scikit-learn matplotlib joblib`.
Optional: `xgboost` (extra candidate), `shap` (extra explanations). The pipeline
degrades gracefully if either is missing.

---

## 4. Run the complete pipeline

```bash
# from inside mg_sn_ai_v1/
python -m src.main
```

Useful options:

```bash
python -m src.main --data /path/to/other.csv         # different dataset
python -m src.main --objective corrosion_rate_mm_yr  # ranking objective (default)
python -m src.main --objective Icorr_uA_cm2 --immersion 96
python -m src.main --objective Ecorr_V --maximise    # maximise instead of minimise
```

Environment overrides: `MGSN_DATA`, `MGSN_OUTPUT`, `MGSN_MODELS`, `MGSN_TARGETS`.

---

## 5. Outputs (written to `outputs/` and `models/`)

| File | Contents |
|---|---|
| `dataset_audit.csv` | per-column audit (dtype, role, ranges, zeros, outliers) |
| `model_comparison.csv` | grouped-CV R²/RMSE/MAE for every candidate |
| `cross_validation_predictions.csv` | grouped OOF predicted vs observed |
| `robustness_results.csv` | held-out-condition / extrapolation metrics |
| `feature_importance.csv` | grouped permutation importance per target |
| `candidate_predictions.csv` | ranked candidate conditions with intervals |
| `model_metadata.json` | schema, transforms, units, scores, limitations |
| `trained_models.joblib` | deployable bundle (pipelines + preprocessing + ranges) |
| `preprocessing_pipeline.joblib` | preprocessing builder settings (documentation) |
| `model_results.png` + 6 more PNGs | distributions, pred-vs-obs, residuals, model comparison, held-out conditions, importance, response-vs-immersion |

---

## 6. Using a saved model on new data

```python
import joblib, pandas as pd
from src import prediction

bundle = joblib.load("models/trained_models.joblib")
new = pd.DataFrame([
    {"electrolyte": "NaCl", "conc_M": 0.3, "immersion_h": 48},   # in-range
    {"electrolyte": "NaCl", "conc_M": 0.3, "immersion_h": 200},  # extrapolation
])
pred = prediction.predict_conditions(bundle, new)
print(pred)   # *_pred, *_lo95, *_hi95, in_training_range, regime
```

Every prediction reports the value, its **original unit**, a **95 % uncertainty
interval**, whether the condition is **in the training range**, and whether it is
**interpolation or extrapolation**. A numerical prediction outside the training
range is labelled `extrapolation` and must not be treated as reliable.

### Rank candidate conditions by a configurable objective

```python
cands = prediction.generate_candidates(bundle, immersion_h=96)
ranked = prediction.rank_candidates(bundle, cands,
                                    objective="corrosion_rate_mm_yr",
                                    minimise=True)
```

---

## 7. Project structure

```
mg_sn_ai_v1/
├── data/      Mg10Sn_synthetic_dataset.csv   (Dataset V1)
├── outputs/   all CSVs, JSON, PNGs
├── models/    trained_models.joblib, preprocessing_pipeline.joblib
├── src/
│   ├── config.py              single source of truth (schema, paths, targets)
│   ├── utils.py               logging, target transforms, metrics
│   ├── data_audit.py          Phase 1 audit + leakage detection
│   ├── preprocessing.py       sklearn ColumnTransformer (leakage-safe)
│   ├── feature_engineering.py feature matrix + condition groups
│   ├── train_models.py        model zoo + grouped-CV selection
│   ├── evaluate_models.py     OOF, metrics, plots
│   ├── robustness.py          held-out-condition / extrapolation tests
│   ├── explainability.py      permutation importance, PDP, (optional SHAP)
│   ├── prediction.py          prediction interface + candidate ranking
│   └── main.py                orchestrates all phases
├── requirements.txt
└── README.md
```

---

## 8. When real experimental data arrives

1. Point `MGSN_DATA` at the new CSV (keep the same column names, or update
   `src/config.py` — the schema lives there alone).
2. Add a `data_origin` column so synthetic/experimental rows are tracked; the
   audit will flag any mixing.
3. Re-run `python -m src.main`. If multiple alloys/compositions appear, add the
   composition column to `NUMERIC_FEATURES` in `config.py` to unlock
   Sn-composition modelling and robustness.
4. Treat all prior synthetic metrics as **superseded** — they never validated
   real behaviour.
