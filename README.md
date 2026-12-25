# CTRL_Classic_ZMPPreview

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `control.reference_tracking` |
| Learning paradigm (method) | non_learning |
| Role | non-learning baseline (counted apart from the models, decision 41) |
| weights_origin | not_applicable (non-learning) |
| evidence_level | not_applicable |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 5).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | non-learning algorithm |
| Data | simulated cart-table walking patterns |
| Verdict | **pass** - below the servo without preview, final centre of mass on the last foot |
| Metric | ZMP RMS error m (lower is better) = **0.0113** (reference: chance / trivial baseline = 0.7492) |
| Compute | CPU, seed 777 |
| Seed repeats (778-781) | 4/4 pass |


## Notes

ZMP preview control (Kajita et al. 2003): LQ integral servo with 1.6 s preview, gains from the discrete Riccati equation (scipy); 20 walks x 2 axes, largest ZMP error 0.169 m, largest final centre-of-mass error 0.0000 m; 0 s CPU; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/nb_ctrl.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/nb_ctrl.py --model zmp_preview
python - <<'EOF'
import json; print(json.load(open("runs/nbc_zmp_preview/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
