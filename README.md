# Assignment 1: Model Forensics - Waterbirds vs. Landbirds

A ResNet-18 classifier distinguishes **waterbirds** from **landbirds**.
Internal evaluation reported 99% (waterbirds) and 98% (landbirds) accuracy,
yet the model fails on the customer's images. This project investigates
**what the model has actually learned** and **why the internal evaluation
was misleading**. The model is never modified or retrained: only its inputs
are changed, using the provided model and the five customer images.

**Diagnosis:** the model relies partly on a spurious background correlation
(water -> waterbird, land -> landbird). For typical-looking birds the bird
features dominate; for less typical birds the background overrides them.
Evaluating on data with the training correlation hides this failure.

---

## Task 1 - Initial inspection and hypotheses

| Image | True class | Background | Prediction |
|---|---|---|---|
| Cape May Warbler | landbird | land | landbird (1.00) |
| Common Tern | waterbird | water | waterbird (1.00) |
| Slaty-backed Gull | waterbird | **land** | **landbird (1.00)** |
| Sooty Albatross | waterbird | **land** | **landbird (1.00)** |
| White Pelican | waterbird | water | waterbird (1.00) |

The prediction matches the bird type in 3/5 images but the **background
type in 5/5**, always with ~100% confidence.

![Predictions](results/task1_predictions.png)

**Hypotheses**
- **H1 - Background shortcut:** the model uses the background instead of
  the bird.
- **H2 - Misleading evaluation:** the internal test data share the
  bird/background correlation of the training data, hiding the failure on
  rare bird/background combinations.
- **H3 - Alternative:** the errors come from the birds' own appearance
  (pose, plumage) or a general domain shift, not from the background.

## Task 2 - Forensic analysis

Bird masks from an independent COCO-pretrained Mask R-CNN separate bird and
background in all experiments. Full method descriptions:
[`task2_notes.md`](task2_notes.md).

### 1. Attribution: Grad-CAM and occlusion sensitivity
Share of the evidence on bird pixels divided by the share of the image the
bird covers (1 = chance level).

| Image | Grad-CAM ratio | Occlusion ratio |
|---|---:|---:|
| Cape May Warbler | 2.60 | 3.13 |
| Common Tern | 2.16 | 2.10 |
| Slaty-backed Gull | 2.93 | 3.54 |
| Sooty Albatross | 2.66 | 1.86 |
| White Pelican | 2.47 | 3.07 |

Both methods agree: the bird is used more than chance, but 62-82% of the
evidence lies on the background, and correct and wrong predictions look
alike. Attribution alone cannot show causation, so controlled experiments
follow.

![Grad-CAM](results/task2_gradcam.png)
![Occlusion](results/task2_occlusion.png)

### 2. Bird only vs. background only
- **Background only (bird removed):** classified by background type in 5/5
  images, e.g. water without any bird -> "waterbird" (P = 0.98-0.99).
- **Bird only (gray background):** Gull and Albatross remain "landbird".

![Isolation](results/task2_expA_isolation.png)

### 3. 5x5 background swap + two-way ANOVA
Every bird is pasted onto every bird-free background (25 images).

| Factor | eta^2 |
|---|---|
| Bird | 75.8% |
| **Background** | **20.8%** |
| Residual | 3.4% |

Tern, Pelican and Warbler keep their class on every background. Gull and
Albatross become correctly "waterbird" on water (P = 0.87-0.98) and
"landbird" on land. The composites come from five scenes, so the effect size
and the consistent flips are the evidence; p-values are indicative only.

![Background swap](results/task2_expB_background_swap.png)

### 4. Dose-response
The background is blended from land (0%) to water (100%); the bird stays
identical (mean over 6 land/water pairs).

| Bird | P(waterbird) at 0% water | at 100% water | Switch point |
|---|---|---|---|
| Slaty-backed Gull | 0.01 | 0.98 | 60% |
| Sooty Albatross | 0.01 | 0.89 | 70% |

![Dose-response](results/task2_expC_dose_response.png)

### 5. Evaluation-shift simulation (tests H2)
Group accuracies measured on the swap composites are combined into the
accuracy a test set would show if a share rho of its birds sat on their
typical background.

| Share on typical background | Waterbird acc. | Landbird acc. |
|---|---:|---:|
| 50% (balanced) | 75.0% | 100.0% |
| 95% (training correlation) | **97.5%** | **100.0%** |
| 100% | 100.0% | 100.0% |

The same model looks almost perfect (close to the reported 99% / 98%) when
the test data follow the training correlation, and much worse on balanced
data.

![Evaluation shift](results/task2_evaluation_shift.png)

### Robustness
All five predictions are identical under three preprocessing variants
(resize 224, resize 256 + center crop 224, horizontal flip).

## Task 3 - Diagnosis

| Hypothesis | Verdict |
|---|---|
| H1 - Background shortcut | **Supported (qualified)** - large causal effect of the background; the bird still dominates for typical birds |
| H2 - Misleading evaluation | **Supported by experiment** - 97.5% / 100% with the training correlation vs. 75% for waterbirds on a balanced set |
| H3 - Bird features / domain shift | **Rejected as sole cause**, contributing factor - weak bird features decide how much the background matters |

**Why 99% / 98% internally?** The model was trained with standard ERM on the
Waterbirds training split, where about 95% of birds appear on their typical
background (Sagawa et al., 2020). The evaluation-shift simulation shows that
on test data with this correlation the model scores 97.5-100%, because the
shortcut and the bird agree for almost all images; the failure on rare
groups (waterbirds on land: 50%) disappears in the average. Worst-group
accuracy was not reported.

**Limitations:** five customer scenes only; swap composites are not
independent samples; few composites per group in the simulation (wide
intervals, especially for landbirds); visible inpainting artifacts. Details:
[`task3_diagnosis.md`](task3_diagnosis.md).

**Recommendation (not part of this analysis - the model was not modified or
retrained):** evaluate per group (bird type x background), report
worst-group accuracy, and retrain with group-balanced data, background
augmentation or Group DRO.

---

## How to run

```bash
pip install -r requirements.txt
# place waterbirds_erm_resnet18_biased.pt (provided by the lecturer) here
python assignment1_model_forensics.py          # add --show to open figures
```

All figures, CSV tables and `summary.txt` are written to `results/`.

## Repository structure

```
assignment1_model_forensics.py   full pipeline (Tasks 1-3)
waterbirds_model.py              model loader (provided)
requirements.txt
task1_hypotheses.md              Task 1 notes
task2_notes.md                   Task 2 methods, results, interpretation
task3_diagnosis.md               Task 3 evidence, verdicts, limitations
images/                          customer images (provided)
results/                         figures, tables, bird masks
```

## References
- Sagawa, S., Koh, P. W., Hashimoto, T. B., Liang, P. (2020).
  *Distributionally Robust Neural Networks for Group Shifts.* ICLR.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep
  Networks via Gradient-based Localization.* ICCV.
- Zeiler, M. D., Fergus, R. (2014). *Visualizing and Understanding
  Convolutional Networks.* ECCV.