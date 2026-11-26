# Assignment 1: Model Forensics - Waterbirds vs. Landbirds

A ResNet-18 classifier distinguishes **waterbirds** from **landbirds**.
Internal evaluation reported 99% (waterbirds) and 98% (landbirds) accuracy,
yet the model fails on the customer's images. This project investigates
**what the model has actually learned** and **why the internal evaluation
was misleading**, without retraining the model.

**Diagnosis:** the model relies on a spurious background correlation
(water -> waterbird, land -> landbird). For birds with less typical
appearance, the background decides the prediction.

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
- **H1 - Background shortcut:** the model classifies the background
  instead of the bird.
- **H2 - Misleading evaluation:** the internal test data share the
  bird/background correlation of the training data, hiding the failure
  on rare bird/background combinations.
- **H3 - Alternative:** the errors come from the birds' own appearance
  (pose, plumage) or a general domain shift, not from the background.

## Task 2 - Forensic analysis

Bird masks are produced by an independent COCO-pretrained Mask R-CNN and
used to separate bird and background in all experiments.

### Method 1 - Grad-CAM with energy-on-bird ratio
Share of Grad-CAM energy on the bird divided by the share of the image the
bird covers (1 = chance level).
- Ratio 2.2-2.9: the heatmap peak lies on the bird,
- but 62-81% of the energy lies on the background.
- Wrong and correct predictions look alike, so Grad-CAM alone is
  **inconclusive** and controlled experiments are needed.

![Grad-CAM](results/task2_gradcam.png)

### Method 2 - Bird only vs. background only
- **Background only (bird removed):** still classified by background type
  in 5/5 images, e.g. water without any bird -> "waterbird" (P = 0.98-0.99).
- **Bird only (gray background):** Gull and Albatross remain "landbird".

![Isolation](results/task2_expA_isolation.png)

### Method 3 - 5x5 background swap + two-way ANOVA
Every bird is pasted onto every bird-free background (25 images); the
log-odds of P(waterbird) are analysed with a two-way ANOVA.

| Factor | eta^2 | F | p-value |
|---|---|---|---|
| Bird | 75.8% | 89.4 | 9.8e-11 |
| **Background** | **20.8%** | 24.5 | 1.2e-6 |
| Residual | 3.4% | | |

Gull and Albatross become correctly "waterbird" on water backgrounds
(P = 0.87-0.98) and "landbird" on land backgrounds.

![Background swap](results/task2_expB_background_swap.png)

### Method 4 - Dose-response
The background is blended gradually from land (0%) to water (100%) while
the bird stays identical (mean over 6 land/water pairs).

| Bird | P(waterbird) at 0% water | at 100% water | Switch point |
|---|---|---|---|
| Slaty-backed Gull | 0.01 | 0.98 | 60% |
| Sooty Albatross | 0.01 | 0.89 | 70% |

![Dose-response](results/task2_expC_dose_response.png)

## Task 3 - Diagnosis

| Hypothesis | Verdict |
|---|---|
| H1 - Background shortcut | **Supported** - large, significant causal effect of the background |
| H2 - Misleading evaluation | **Supported** as explanation (internal test set not available) |
| H3 - Bird features / domain shift | **Rejected as sole cause**, contributing factor |

**Why 99% / 98% internally?** The model was trained with standard ERM on
the Waterbirds training split, where about 95% of birds appear on their
typical background (Sagawa et al., 2020). If the internal test data follow
the same correlation, the shortcut is almost always right, and average
per-class accuracy hides the failure on rare groups. Worst-group accuracy
was not reported.

**Recommendation:** evaluate per group (bird type x background), report
worst-group accuracy, and retrain with group-balanced data, background
augmentation or Group DRO.

Details: [`task1_hypotheses.md`](task1_hypotheses.md),
[`task2_notes.md`](task2_notes.md), [`task3_diagnosis.md`](task3_diagnosis.md).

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
task2_notes.md                   Task 2 notes
task3_diagnosis.md               Task 3 notes
images/                          customer images (provided)
results/                         figures, tables, bird masks
```

## References
- Sagawa, S., Koh, P. W., Hashimoto, T. B., Liang, P. (2020).
  *Distributionally Robust Neural Networks for Group Shifts.* ICLR.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from
  Deep Networks via Gradient-based Localization.* ICCV.