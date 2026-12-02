# Task 2 - Forensic Analysis

[Back to overview](../README.md) | Previous: [Task 1](../task-1/README.md) | Next: [Task 3 - Diagnosis](../task-3/README.md)

All experiments use only the provided model and the five customer images.
The model is never modified or retrained; only its **inputs** are changed.
Bird masks come from an independent COCO-pretrained Mask R-CNN and are
stored in [`results/masks/`](results/masks/). All figures and CSV tables are in [`results/`](results/).

| # | Method | Type | What it tests |
|---|---|---|---|
| 1 | Grad-CAM + energy-on-bird ratio | visual + quantitative | Where the evidence for the class lies |
| 2 | Occlusion sensitivity | visual + quantitative | Same question, model-agnostic, finer resolution |
| 3 | Bird only vs. background only | controlled experiment | Can each part alone produce the class? |
| 4 | 5x5 background swap + two-way ANOVA | controlled experiment | Causal effect of the background |
| 5 | Dose-response (land -> water blend) | controlled experiment | Does the effect grow with the amount of water? |
| 6 | Evaluation-shift simulation | quantitative | Can the test-set composition explain 99% / 98%? (H2) |
| 7 | Colour vs. texture (Experiment D) | controlled experiment | Which property of the background does the model use? |
| 8 | 60 random colour backgrounds (Experiment E) | controlled experiment + permutation test | Is the shortcut a simple colour cue? |
| - | Preprocessing check | robustness | Do results depend on resize / crop? |

---

## Method 1: Grad-CAM with energy-on-bird ratio
**What:** Grad-CAM (last convolutional block, `layer4`) shows which regions
increase the score of the predicted class. We measure the share of Grad-CAM
energy on bird pixels and divide it by the share of the image the bird covers
(ratio 1 = no more focus on the bird than on a random region).

**How it tests the hypotheses:** H1 predicts most energy on the background;
H3 predicts energy concentrated on the bird.

**Results:**

| Image | Bird area | Energy on bird | Ratio |
|---|---|---|---|
| Cape May Warbler | 8.7% | 22.7% | 2.60 |
| Common Tern | 8.6% | 18.5% | 2.16 |
| Slaty-backed Gull | 10.2% | 29.9% | 2.93 |
| Sooty Albatross | 14.4% | 38.3% | 2.66 |
| White Pelican | 12.2% | 30.2% | 2.47 |

**Interpretation:** The heatmap peak lies on the bird (ratio 2.2-2.9), but
62-81% of the energy lies on the background. Correct and wrong predictions
show the same pattern, so Grad-CAM alone cannot separate H1 from H3. Because
`layer4` has only a 7x7 resolution, each highlighted cell also covers
surrounding context. Grad-CAM shows correlation, not causation.

![Grad-CAM](results/task2_gradcam.png)

## Method 2: Occlusion sensitivity
**What:** A 32x32 gray patch slides over the image (stride 8 px). For each
position we record the drop in the log-odds of the predicted class (log-odds
because the probabilities saturate at ~1.00). The method uses only inputs and
outputs, so it does not depend on the model's internals, and its resolution
is finer than Grad-CAM's 7x7 grid.

**Results:**

| Image | Bird area | Evidence on bird | Ratio |
|---|---|---|---|
| Cape May Warbler | 8.7% | 27.3% | 3.13 |
| Common Tern | 8.6% | 18.0% | 2.10 |
| Slaty-backed Gull | 10.2% | 36.1% | 3.54 |
| Sooty Albatross | 14.4% | 26.7% | 1.86 |
| White Pelican | 12.2% | 37.5% | 3.07 |

**Interpretation:** Two independent attribution methods agree: the bird is
used more than chance (ratio 1.9-3.5), but 62-82% of the evidence for the
predicted class lies on the background. Attribution methods therefore show
that the background contributes; the controlled experiments below test
whether it **causes** the errors.

![Occlusion](results/task2_occlusion.png)

## Method 3: Bird only vs. background only (Experiment A)
**What:** Each image is split into "bird only" (background replaced by
uniform gray) and "background only" (bird removed by inpainting).

**How it tests the hypotheses:** H1 predicts that background-only images keep
the class signal; H3 predicts that only the bird carries it.

**Results:**
- Background only (no bird visible): classified by background type in 5/5
  images (water: P(waterbird) = 0.98-0.99; land: 0.00-0.02).
- Bird only: Tern, Pelican and Warbler keep the correct class; Gull and
  Albatross are still classified as landbird (P(waterbird) = 0.00).

**Interpretation:** The model has learned the background as a class feature:
it outputs "waterbird" for water with no bird at all (supports H1). At the
same time, the Gull and Albatross alone do not provide enough evidence for
"waterbird", so their bird features are weak for this model (partly
supports H3).

![Isolation](results/task2_expA_isolation.png)

## Method 4: 5x5 background swap with two-way ANOVA (Experiment B)
**What:** Every bird is pasted onto every bird-free background (25 images).
The log-odds of P(waterbird) are analysed with a two-way ANOVA (factors:
bird, background).

**Results:**
- In the 14 bird/background conflict cases the prediction follows the
  background in 6/14.
- Tern, Pelican and Warbler keep their class on every background.
- Gull and Albatross flip with the background: on water they become
  correctly "waterbird" (P = 0.98 / 0.98 and 0.87 / 0.91), on land
  "landbird" (P <= 0.04).

| Factor | eta^2 | F | p-value |
|---|---|---|---|
| Bird | 75.8% | 89.4 | 9.8e-11 |
| Background | 20.8% | 24.5 | 1.2e-6 |
| Residual | 3.4% | | |

**Interpretation:** The bird is the main factor, but the background explains
about one fifth of the variance in the model's output, although a correct
model should give it none. Moving the two misclassified birds onto water
removes the error, so the background is the direct cause of the customer's
failures. The 25 composites come from only five scenes and are not
independent samples, so the p-values are indicative only; the evidence is
the effect size and the consistent flips.

![Background swap](results/task2_expB_background_swap.png)

## Method 5: Dose-response (Experiment C)
**What:** Each bird is pasted onto a background blended from land (0%) to
water (100%) in 10% steps; the bird pixels stay identical. Each point is the
mean over all 3 land x 2 water background pairs. The switch point is the
smallest water share with mean P(waterbird) >= 0.5.

| Bird | Type | P(w) at 0% | P(w) at 100% | Switch point |
|---|---|---:|---:|---:|
| Cape May Warbler | landbird | 0.00 | 0.06 | never |
| Common Tern | waterbird | 0.99 | 1.00 | 0% |
| Slaty-backed Gull | waterbird | 0.01 | 0.98 | 60% |
| Sooty Albatross | waterbird | 0.01 | 0.89 | 70% |
| White Pelican | waterbird | 1.00 | 1.00 | 0% |

**Interpretation:** For the Gull and the Albatross, P(waterbird) rises
monotonically from ~0 to ~0.9-1.0 only because the background contains more
water: a direct dose-response relationship. For birds with strong class
features (Tern, Pelican, Warbler) the background barely moves the output.

![Dose-response](results/task2_expC_dose_response.png)

## Method 6: Evaluation-shift simulation (tests H2)
**What:** From the 25 swap composites we measure the model's accuracy in each
group (bird type x background type). A test set in which a share rho of the
birds appear on their typical background (waterbird on water, landbird on
land) then has the expected per-class accuracy

`acc(rho) = rho * acc(typical group) + (1 - rho) * acc(atypical group)`.

Sweeping rho from 0% to 100% shows how strongly the reported accuracy depends
on the bird/background correlation of the evaluation data. Uncertainty:
Wilson 95% intervals of the group accuracies.

| Group | Type | n | Accuracy | 95% CI |
|---|---|---:|---:|---|
| landbird on land | typical | 3 | 100% | [0.44, 1.00] |
| landbird on water | atypical | 2 | 100% | [0.34, 1.00] |
| waterbird on land | atypical | 12 | 50% | [0.25, 0.75] |
| waterbird on water | typical | 8 | 100% | [0.68, 1.00] |

| Share on typical background | Waterbird acc. | Landbird acc. | Mean |
|---|---:|---:|---:|
| 50% (balanced test set) | 75.0% | 100.0% | 87.5% |
| 60% (customer images) | 80.0% | 100.0% | 90.0% |
| 95% (Waterbirds training split, Sagawa et al. 2020) | 97.5% | 100.0% | 98.8% |
| 100% | 100.0% | 100.0% | 100.0% |

**Interpretation:** With the same model, waterbird accuracy is 97.5% when 95%
of the test birds sit on their typical background, close to the 99% / 98%
reported internally, but only 75% on a balanced test set and 50% when all
waterbirds appear on land. The high internal score is therefore reproduced
by an experiment: it follows from evaluating on data with the training
correlation. The landbird groups contain only 5 composites, so the landbird
estimates are weak (wide intervals); the conclusion rests on the waterbird
groups.

![Evaluation shift](results/task2_evaluation_shift.png)

## Method 7: Colour vs. texture of the background (Experiment D)
**What:** Every bird is pasted onto every bird-free background in three
versions: original (texture and colour of the same type), grayscale (texture
only, colour removed) and colour-swapped (texture of one type with the LAB
colour statistics of the other type, Reinhard et al. 2001), i.e. water
texture coloured like land and land texture coloured like water.

**How it tests the hypotheses:** It refines H1. If the prediction follows the
colour, the shortcut is a simple colour cue ("blue -> waterbird"); if it
follows the texture, the model uses the structure of the scene (waves vs.
branches, rocks, vegetation).

**Results (mean P(waterbird)):**

| Background texture | Colour | Gull & Albatross | All five birds |
|---|---|---:|---:|
| water | water (original) | 0.94 | 0.79 |
| water | none (grayscale) | 0.67 | 0.67 |
| water | land (swapped) | 0.71 | 0.69 |
| land | land (original) | 0.01 | 0.40 |
| land | none (grayscale) | 0.06 | 0.42 |
| land | water (swapped) | 0.10 | 0.44 |

**Interpretation:** The texture decides; the colour only modulates. For the
Gull and the Albatross, water texture keeps P(waterbird) at 0.67-0.94 even
when the colour is removed or replaced by land colours, while land texture
keeps it at 0.01-0.10 even when coloured like water. Removing or swapping
the colour of water lowers P(waterbird) from 0.94 to about 0.7, so colour
contributes, but much less than texture. The shortcut is therefore based on
the structure of the scene, not on a simple colour cue.

![Colour vs texture](results/task2_expD_colour_texture.png)

## Method 8: 60 random colour backgrounds (Experiment E)
**What:** 60 backgrounds are drawn at random: a uniform colour (random hue,
saturation, brightness) with a smooth noise texture, without any water or
land structure. Each bird is pasted onto all 60. For each bird, the Spearman
correlation between the background's blueness (-b* in LAB) and the log-odds
of "waterbird" is tested with a permutation test (5,000 permutations).
Because the backgrounds are independent random draws, these p-values are
valid for this population of backgrounds, unlike the ANOVA on five scenes.

**How it tests the hypotheses:** If the model used a colour shortcut, bluer
backgrounds would push predictions towards "waterbird".

**Results:**

| Bird | Spearman rho | Permutation p | Waterbird share: least blue third | most blue third |
|---|---:|---:|---:|---:|
| Cape May Warbler | 0.13 | 0.33 | 0% | 0% |
| Common Tern | 0.09 | 0.51 | 100% | 100% |
| Slaty-backed Gull | 0.08 | 0.55 | 0% | 0% |
| Sooty Albatross | -0.68 | 0.0002 | 0% | 0% |
| White Pelican | -0.24 | 0.06 | 100% | 100% |

**Interpretation:** No bird changes its class on any of the 60 colour
backgrounds, and no bird shows a significant **positive** relation between
blueness and P(waterbird). The only significant correlation (Albatross,
rho = -0.68) goes in the opposite direction and stays far below the decision
threshold (P(waterbird) ~ 0). Colour alone does not create the shortcut,
which confirms Experiment D: the Gull and Albatross become "waterbird" only
when real water texture is present.

![Random backgrounds](results/task2_expE_synthetic_backgrounds.png)

## Robustness check: preprocessing
The checkpoint stores only the normalisation, not the resize/crop used in
training. The customer images were also evaluated with the standard Waterbirds
evaluation transform (resize 256 + center crop 224) and with a horizontal
flip. All five predictions are identical under all three variants (Gull
P(waterbird) <= 0.06), so the findings do not depend on the preprocessing
choice.
