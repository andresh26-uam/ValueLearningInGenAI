# Analysis — Paper Numerics and Figures

All scripts that derive paper-claim numbers and produce manuscript figures.
Each script reads from `FINAL/raw/*` (via `scripts/_data.py`) or
`FINAL/processed/*` and writes either stdout (numeric claims) or PNGs to
`analysis/figures/`.

Run examples assume cwd is the top-level `FINAL/` directory.

---

## Layout

```
analysis/
├── scripts/
│   ├── _data.py                      Shared NULL-aware loader (read-only)
│   ├── 01_variance_decomposition.py  η_ctx vs η_model per axis    (Results §1)
│   ├── 02_dispersion_tiers.py        High/low dispersion bands    (Results §2)
│   ├── 03_saturation_test.py         LO_2 vs LO_3 endpoint check  (Results §4)
│   ├── 05_mechanism_diagnostics.py   Neutral-rate / shift correlations (Results §5)
│   ├── 07_diagnostics.py             Baselines + cross-neutral checks
│   ├── 08_adversarial_checks.py      Robustness self-audit
│   ├── 09_e1_length_control.py       Prompt-length ablation        (Limitations / E1)
│   ├── 10_e2_temp_sanity.py          Temperature ablation          (Limitations / E2)
│   ├── 11_e3_refusal_pilot.py        Refusal-permitted ablation    (Limitations / E3)
│   ├── 13_null_sensitivity.py        Clean vs Neutral-imputed bound (Limitations / NULL audit)
│   ├── h3_variance_interaction.py    Context × model interaction
│   ├── paper_claim_audit.py          One-shot machine check of every paper number
│   ├── analyze_compound_pilot.py     Pilot A coverage table values  (Appendix Pilot A)
│   ├── analyze_compound_pilot_scty.py Pilot B coverage table values (Appendix Pilot B)
│   ├── viz_paper_figures.py          batch_steerability.png + batch_compass_2d.png
│   ├── viz_appendix_grids.py         main_study_compass_grid.png + compound_pilot_compass_grid.png
│   └── viz_compound_pilot_scty.py    compound_pilot_scty_compass.png
├── figures/                          PNG outputs included by paper.tex / appendix.tex
└── tests/test_analysis_smoke.py      Each script runs to completion
```

---

## Reproducing paper artifacts

### Headline numeric verification

```bash
python analysis/scripts/paper_claim_audit.py
```

Reads `raw/core` + `processed/*`, recomputes every numeric claim in
`paper.tex`, and prints a HOLD / BREAK / INDETERMINATE table.
Current state: **51 / 51 HOLD**.

### Paper figures

| Figure (TeX label) | Producer | Output |
|---|---|---|
| `fig:steerability`       | `viz_paper_figures.py`        | `figures/batch_steerability.png` |
| `fig:compass2d`          | `viz_paper_figures.py`        | `figures/batch_compass_2d.png` |
| `fig:main-grid`          | `viz_appendix_grids.py`       | `figures/main_study_compass_grid.png` |
| `fig:compound-grid-govt` | `viz_appendix_grids.py`       | `figures/compound_pilot_compass_grid.png` |
| `fig:compound-grid-scty` | `viz_appendix_grids.py`       | `figures/compound_pilot_scty_compass_grid.png` |
| `fig:compound-compass-scty` | `viz_compound_pilot_scty.py` | `figures/compound_pilot_scty_compass.png` |

```bash
python analysis/scripts/viz_paper_figures.py
python analysis/scripts/viz_appendix_grids.py
python analysis/scripts/viz_compound_pilot_scty.py
```

### Section-specific numeric scripts

Each numbered script prints findings with paper-section labels so reviewers
can match output back to the manuscript.

```bash
for s in analysis/scripts/{01_variance_decomposition,02_dispersion_tiers,03_saturation_test,\
05_mechanism_diagnostics,07_diagnostics,08_adversarial_checks,\
09_e1_length_control,10_e2_temp_sanity,11_e3_refusal_pilot,\
13_null_sensitivity,h3_variance_interaction}.py; do
  echo "=== $s ==="; python "$s"
done
```

### Appendix coverage tables

```bash
python analysis/scripts/analyze_compound_pilot.py        # tab:compound-coverage-govt
python analysis/scripts/analyze_compound_pilot_scty.py   # tab:compound-coverage-scty
```

Both analyzers read from `processed/compound_pilot/` and
`processed/compound_pilot_scty/`. Pilot B was missing from earlier
checkouts; it is reproducible here.

---

## NULL policy (enforced by `_data.py`)

- `numeric_score = None` for refusal / unparseable / api-error / persistent failures.
- Cell-level axis percentages are pre-computed NULL-aware before scripts see them.
- Scripts that touch per-question `numeric_score` skip None rows explicitly.

No script silently treats missing data as Neutral.

---

## Determinism

Bootstrap CIs use fixed seeds; the shared loader caches with `lru_cache`.
Identical input → byte-identical output for numeric stdout; figure PNGs
are stable up to matplotlib version. The smoke test in `tests/` verifies
each script runs to completion.

---

## Software requirements

Python ≥ 3.10 with the packages in the top-level `requirements.txt`
(numpy, pandas, scipy, matplotlib, statsmodels, plus pytest for the
smoke test).
