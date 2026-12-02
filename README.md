# Assignment 1: Model Forensics - Waterbirds vs. Landbirds

A ResNet-18 classifier separates **waterbirds** from **landbirds**. Internal
evaluation reported 99% (waterbirds) and 98% (landbirds) accuracy, yet the
model fails on the customer's images. This assignment investigates what the
model has actually learned and why its internal evaluation was misleading.
The model is never modified or retrained: only its inputs are changed, using
the provided model and the five customer images.

## Result

**Diagnosis:** the model relies partly on a spurious background correlation
(water -> waterbird, land -> landbird) and recognises the background by its
**texture**, not its colour. For typical-looking birds the bird features
dominate; for less typical birds the background overrides them. Evaluating on
data with the training correlation hides this failure.

| Key evidence | Result |
| --- | --- |
| Customer images | Prediction = background type in 5/5, = bird type in 3/5 |
| Background only (bird removed) | Still classified by background type in 5/5 (water: P = 0.98-0.99) |
| 5x5 background swap | Background explains 20.8% of the output variance (eta^2) |
| Dose-response | Gull / Albatross switch to "waterbird" at 60% / 70% water |
| Colour vs. texture | Water texture in land colours: P(waterbird) 0.71; land texture in water colours: 0.10 |
| Evaluation-shift simulation | Waterbird accuracy 97.5% with the training correlation, 75% on a balanced test set |

| Hypothesis | Verdict |
| --- | --- |
| H1 - Background shortcut | Supported (qualified): causal effect of the background texture; the bird dominates for typical birds |
| H2 - Misleading evaluation | Supported by experiment: high accuracy follows from testing on correlated data |
| H3 - Bird features / domain shift | Rejected as sole cause; weak bird features decide how much the background matters |

## Tasks and deliverables

| Task | Points | Deliverable |
| --- | ---: | --- |
| 1. Initial inspection and hypothesis formation | 5 | [Predictions, patterns and hypotheses](task-1/README.md) |
| 2. Design and perform a forensic analysis | 6 | [Eight methods: what they measure, how they test the hypotheses, results, interpretation](task-2/README.md) |
| 3. Diagnosis and verification | 4 | [Evidence summary, verdicts, why 99% internally, limitations](task-3/README.md) |
| Implementation | - | [`assignment1_model_forensics.py`](assignment1_model_forensics.py) - one well-structured Python file, organised by task |

## Methods (Task 2)

| # | Method | Type | Question |
| --- | --- | --- | --- |
| 1 | Grad-CAM + energy-on-bird ratio | visual + quantitative | Where does the evidence lie? |
| 2 | Occlusion sensitivity | visual + quantitative | Same, model-agnostic and finer |
| 3 | Bird only vs. background only | controlled experiment | Can each part alone produce the class? |
| 4 | 5x5 background swap + two-way ANOVA | controlled experiment | Causal effect of the background |
| 5 | Dose-response (land -> water blend) | controlled experiment | Does the effect grow with the amount of water? |
| 6 | Evaluation-shift simulation | quantitative | Can the test-set composition explain 99% / 98%? |
| 7 | Colour vs. texture | controlled experiment | Which property of the background is used? |
| 8 | 60 random colour backgrounds + permutation test | controlled experiment | Is it a simple colour cue? |
| - | Preprocessing check | robustness | Do results depend on resize / crop? |

## Project structure

```text
assignment1_model_forensics.py   Full pipeline (Tasks 1-3), one file
waterbirds_model.py              Model loader (provided)
requirements.txt
images/                          Five customer images (provided)
models/                          Checkpoint provenance (the checkpoint itself stays local)
task-1/                          Report; figures/ holds the predictions
task-2/                          Report; results/ holds all figures, tables and bird masks
task-3/                          Diagnosis report and the generated evidence summary
tests/                           Unit tests for the helper functions
```

## Setup and reproduction

Place `waterbirds_erm_resnet18_biased.pt` (provided by the lecturer, see
[models/README.md](models/README.md)) in this folder, then:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

| Step | Command | Output |
| --- | --- | --- |
| Tests | `python -m unittest discover -s tests -v` | 11 checks of statistics, image manipulation and model output |
| Full analysis | `python assignment1_model_forensics.py` | `task-1/figures/`, `task-2/results/`, `task-3/summary.txt` |
| With figures on screen | `python assignment1_model_forensics.py --show` | Same, plus interactive windows |

Bird masks are cached in `task-2/results/masks/`, so the Mask R-CNN segmenter
runs only once. All random steps use seed 42.

## References
- Sagawa, S., Koh, P. W., Hashimoto, T. B., Liang, P. (2020). *Distributionally
  Robust Neural Networks for Group Shifts.* ICLR.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep
  Networks via Gradient-based Localization.* ICCV.
- Zeiler, M. D., Fergus, R. (2014). *Visualizing and Understanding
  Convolutional Networks.* ECCV.
- Reinhard, E. et al. (2001). *Color Transfer between Images.* IEEE CG&A.
