# Task 2 - Forensic Analysis

[Back to overview](../README.md) | Previous: [Task 1](../task-1/README.md) | Next: [Task 3 - Diagnosis](../task-3/README.md)

We tested the supplied model on the five customer images and controlled variants of
them. The classifier weights were kept fixed throughout. Bird masks come from an
independent COCO-pretrained Mask R-CNN and are stored in
[`results/masks/`](results/masks/). All figures and CSV tables are in
[`results/`](results/).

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

**How it tests the hypotheses:** Compare area-normalised attribution on bird and
background to assess H1 versus H3; total background energy alone is not a test because
background occupies about 86-91% of each image.

**Results:**

| Image | Bird area | Energy on bird | Ratio |
|---|---|---|---|
| Cape May Warbler | 8.7% | 22.7% | 2.60 |
| Common Tern | 8.6% | 18.5% | 2.16 |
| Slaty-backed Gull | 10.2% | 29.9% | 2.93 |
| Sooty Albatross | 14.4% | 38.3% | 2.66 |
| White Pelican | 12.2% | 30.2% | 2.47 |

**Interpretation:** Attribution is concentrated on the bird relative to its
area (ratio 2.2-2.9), but
62-81% of the energy lies on the background, which occupies about 86-91%
of the image. Its larger total energy is therefore not evidence of
disproportionate background reliance; the area-normalised ratios favour the bird. Correct and wrong predictions
show the same pattern, so Grad-CAM alone cannot separate H1 from H3. Because
`layer4` has only a 7x7 resolution, each highlighted cell also covers
surrounding context. Grad-CAM shows correlation, not causation.

![Grad-CAM](results/task2_gradcam.png)

## Method 2: Occlusion sensitivity

**What:** A 32x32 gray patch slides over the image (stride 8 px). For each
position we record the drop in the log-odds of the predicted class (log-odds
because the probabilities saturate at ~1.00). Log-odds are computed directly
as the difference of the two logits, without probability clipping. The method uses only inputs and
outputs, so it does not depend on the model's internals, and its resolution
is finer than Grad-CAM's 7x7 grid.

**How it tests the hypotheses:** H1 predicts sensitivity to background occlusion; H3
predicts sensitivity mainly to bird occlusion. Compare the area-normalised effects,
because background occupies about 86-91% of the image.

**Results:**

| Image | Bird area | Evidence on bird | Ratio |
|---|---|---|---|
| Cape May Warbler | 8.7% | 27.4% | 3.13 |
| Common Tern | 8.6% | 18.0% | 2.10 |
| Slaty-backed Gull | 10.2% | 36.1% | 3.54 |
| Sooty Albatross | 14.4% | 26.7% | 1.86 |
| White Pelican | 12.2% | 37.1% | 3.03 |

**Interpretation:** Two independent attribution methods agree: the bird is used more
than chance (ratio 1.9-3.5), but 63-82% of the evidence for the predicted class lies
on the background. Background occupies about 86-91% of each image, so this total share
alone does not imply a background shortcut. The area-normalised ratios show greater
sensitivity on the bird. The controlled experiments below test whether changing the
background can cause the prediction to change.

![Occlusion](results/task2_occlusion.png)

## Method 3: Bird only vs. background only (Experiment A)

**What:** Each image is split into "bird only" (background replaced by
uniform gray) and "background only" (bird removed by inpainting).

**How it tests the hypotheses:** H1 predicts that background-only images keep the
class signal; H3 predicts that only the bird carries it.

**Results:**

- Bird-removed inputs (the Pelican reflection remains): classified by background type in 5/5
  images (water: P(waterbird) = 0.98-0.99; land: 0.00-0.02).
- Bird only: Tern, Pelican and Warbler keep the correct class; Gull and
  Albatross are still classified as landbird (P(waterbird) = 0.00).

**Interpretation:** The model has learned the background as a class feature: it
outputs "waterbird" on bird-removed water scenes (supports H1), although the Pelican
reflection is a remaining bird-related cue. At the same time, the Gull and Albatross
alone do not provide enough evidence for "waterbird", so their bird features are weak
for this model (partly supports H3).

### Blank-image control

**What:** Evaluate a uniform neutral gray image (RGB 128/128/128) and a
uniform image using the bird-only fill colour (RGB 124/116/104), with no bird
and no land or water scene. The pipeline saves predictions and unrounded
probabilities to `results/task2_blank_controls.csv`.

**How it tests the hypotheses:** If a featureless image receives high landbird
confidence, a landbird output need not mean that land was detected. This separates an
uninformative-input class preference from evidence for H1. The fill-colour control
also contextualises the bird-only experiment.

**Measured results:** Neutral gray (128/128/128) gives P(landbird) = 0.998898
(99.8898%); the bird-only fill colour (124/116/104) gives 0.998888 (99.8888%). Both
are classified as landbird without a bird or a land scene. These measurements are
saved in `results/task2_blank_controls.csv`.

**Interpretation:** The high-confidence landbird output on gray weakens "land implies
landbird" as a mechanism claim. It does not explain away the swaps: changing only the
scene still flips Gull and Albatross predictions. Blank images are outside the
natural-image domain and have no bird-class label, so their outputs are class
preferences, not accuracy measurements.

**Limitation:** The Pelican's reflection remains in the bird-removed water scene and
in backgrounds derived from it. These inputs are not entirely free of bird-related
cues. There are only two water backgrounds (Tern and Pelican), so this limits both
isolation and swap conclusions.

![Isolation](results/task2_expA_isolation.png)

## Method 4: 5x5 background swap with two-way ANOVA (Experiment B)

**What:** Every bird is pasted onto every bird-removed background (25 images).
The log-odds of P(waterbird) are analysed with a two-way ANOVA (factors:
bird, background).

**How it tests the hypotheses:** H1 predicts a score shift or class flip when the same
bird is placed on a different background; H3 alone predicts that preserving the bird
should preserve the decision.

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

**Interpretation:** The bird is the main factor, but the background explains about one
fifth of the variance in the clipped log-odds used here. Moving the two misclassified
birds onto water removes the errors in these composites. This supports a background
effect for these examples, subject to the mask and reflection limitations above. The
25 composites come from only five scenes and are not independent samples, so the
p-values are indicative only; the evidence is the effect size and the consistent
flips.

![Background swap](results/task2_expB_background_swap.png)

## Method 5: Dose-response (Experiment C)

**What:** Each bird is pasted onto a background blended from land (0%) to
water (100%) in 10% steps; the bird pixels stay identical. Each point is the
mean over all 3 land x 2 water background pairs. The switch point is the
smallest water share with mean P(waterbird) >= 0.5.

**How it tests the hypotheses:** H1 predicts changing waterbird scores as the
background blend changes while bird pixels stay fixed. H3 alone predicts little
response; blending artifacts remain a possible confound.

| Bird | Type | P(w) at 0% | P(w) at 100% | Switch point |
|---|---|---:|---:|---:|
| Cape May Warbler | landbird | 0.00 | 0.06 | never |
| Common Tern | waterbird | 0.99 | 1.00 | 0% |
| Slaty-backed Gull | waterbird | 0.01 | 0.98 | 60% |
| Sooty Albatross | waterbird | 0.01 | 0.89 | 70% |
| White Pelican | waterbird | 1.00 | 1.00 | 0% |

**Interpretation:** For the Gull and Albatross, mean P(waterbird) rises from about 0
to 0.9-1.0 as the background moves toward the water scene. The bird pixels are fixed,
so the response is attributable to the background intervention; it may include effects
of blending artifacts. For birds with strong class features (Tern, Pelican, Warbler)
the background barely moves the output.

![Dose-response](results/task2_expC_dose_response.png)

## Method 6: Evaluation-shift simulation (tests H2)

**What:** From the 25 swap composites we measure the model's accuracy in each
group (bird type x background type). A test set in which a share rho of the
birds appear on their typical background (waterbird on water, landbird on
land), with the same share within each class, then has the descriptive
composite-based per-class accuracy

`acc(rho) = rho * acc(typical group) + (1 - rho) * acc(atypical group)`.

**How it tests the hypotheses:** H2 predicts that reweighting the same group rates
toward typical backgrounds raises aggregate accuracy. This tests the proposed
mechanism, not the composition of the unavailable internal test set.

Sweeping rho from 0% to 100% shows how strongly the reported accuracy depends on the
bird/background correlation of the evaluation data. These are sensitivity scenarios
based on reused scenes, not estimates of population accuracy. We omit population
confidence intervals because the composites reuse the same subjects and backgrounds.

| Group | Type | n | Accuracy |
|---|---|---:|---:|
| landbird on land | typical | 3 | 100% |
| landbird on water | atypical | 2 | 100% |
| waterbird on land | atypical | 12 | 50% |
| waterbird on water | typical | 8 | 100% |

All landbird results come from one individual, the Cape May Warbler; multiple
backgrounds do not add independent landbird examples.

| Share on typical background | Waterbird acc. | Landbird acc. | Mean |
|---|---:|---:|---:|
| 50% (balanced test set) | 75.0% | 100.0% | 87.5% |
| 95% (Waterbirds training split, Sagawa et al. 2020) | 97.5% | 100.0% | 98.8% |
| 100% | 100.0% | 100.0% | 100.0% |

**Interpretation:** With the same model, waterbird accuracy is 97.5% when 95% of the
test birds sit on their typical background, close to the 99% / 98% reported
internally, but only 75% on a balanced test set and 50% when all waterbirds appear on
land. This illustrates a mechanism that could explain high internal scores; it does
not reproduce or verify the actual internal evaluation, whose data and group
composition are unavailable.

The five customer images have different typical-background shares per class: 50% for
waterbirds and 100% for landbirds. Applying those shares to the composite group rates
gives 75% and 100%, respectively: 80% overall when weighted by the customer's four
waterbirds and one landbird. Actual customer accuracy is 60% (waterbirds 50%,
landbirds 100%). This gap shows that rates from the composites do not predict the
original scenes exactly. The script saves this separate comparison in
`results/task2_evaluation_shift_customer.csv`; the plot uses only scenarios with equal
typical shares within each class.

![Evaluation shift](results/task2_evaluation_shift.png)

## Method 7: Colour vs. texture of the background (Experiment D)

**What:** Every bird is pasted onto every bird-removed background in three
versions: original (unchanged scene), grayscale (chromatic colour removed) and colour-swapped (texture of one type with the LAB
colour statistics of the other type, Reinhard et al. 2001), i.e. water
texture coloured like land and land texture coloured like water.

**How it tests the hypotheses:** This refines H1. Predictions that follow the
transferred colour would support a colour cue. Predictions that remain closer to the
source scene suggest that spatial structure also matters. The intervention does not
separate texture from shape or brightness.

**Results (mean P(waterbird)):**

| Background texture | Colour | Gull & Albatross | All five birds |
|---|---|---:|---:|
| water | water (original) | 0.94 | 0.79 |
| water | none (grayscale) | 0.67 | 0.67 |
| water | land (swapped) | 0.71 | 0.69 |
| land | land (original) | 0.01 | 0.40 |
| land | none (grayscale) | 0.06 | 0.42 |
| land | water (swapped) | 0.10 | 0.44 |

**Interpretation:** Scene structure contributes beyond a simple colour cue. For the
Gull and the Albatross, water texture keeps P(waterbird) at 0.67-0.94 even when the
colour is removed or replaced by land colours, while land texture keeps it at
0.01-0.10 even when coloured like water. Removing or swapping the colour of water
lowers P(waterbird) from 0.94 to about 0.7, so colour contributes. These interventions
preserve several scene properties, including shape and spatial brightness patterns, so
they do not isolate texture alone.

![Colour vs texture](results/task2_expD_colour_texture.png)

## Method 8: 60 random colour backgrounds (Experiment E)

**What:** 60 backgrounds are drawn at random: a uniform colour (random hue,
saturation, brightness) with a smooth noise texture, without any water or
land structure. Each bird is pasted onto all 60. For each bird, the Spearman
correlation between the background's blueness (-b* in LAB) and the log-odds
of "waterbird" is tested with a permutation test (5,000 permutations).
The permutation test concerns this synthetic background distribution for
each fixed bird. The five tests are exploratory, and they do not represent
independent samples of natural bird scenes.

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

**Interpretation:** No bird changes its class on any of the 60 colour backgrounds, and
no bird shows a significant **positive** relation between blueness and P(waterbird).
The only significant correlation (Albatross, rho = -0.68) goes in the opposite
direction and stays far below the decision threshold (P(waterbird) ~ 0). Colour alone
does not create the shortcut, which is consistent with Experiment D within these
tested inputs. This does not prove that water texture is the only cue that could
change the decision.

![Random backgrounds](results/task2_expE_synthetic_backgrounds.png)

## Robustness check: preprocessing

**How it tests the hypotheses:** If the original failures were specific to
one preprocessing choice, these alternative transforms might remove them.
Stable classes weaken that alternative explanation for these five inputs.

The checkpoint stores only the normalisation, not the resize/crop used in training.
The customer images were also evaluated with the additional evaluation transform
(resize 256 + center crop 224) and with a horizontal flip. All five predictions are
identical under all three variants (Gull P(waterbird) <= 0.06), so the original-image
class predictions are stable under these tested variants; this does not establish
robustness of every intervention.
