# Task 2 - Forensic Analysis

## Method 1: Grad-CAM + energy-on-bird ratio
What: Grad-CAM (last conv block, layer4) shows which regions increase the
score of the predicted class. Using bird masks from an independent
Mask R-CNN, we measure the share of Grad-CAM energy on the bird and
compare it to the share of the image the bird covers (ratio 1 = chance).

Results: The heatmap peak lies on the bird in all five images
(ratio 2.0-3.0 > 1). However, only 18-38% of the total energy falls on
the bird; 62-82% lies on the surrounding background.

Interpretation: Grad-CAM alone is inconclusive. The model attends to the
bird region, yet the two misclassified waterbirds (gull, albatross) show
the same pattern as the correct images, so "looking at the bird" does not
explain the errors. Because layer4 has only a 7x7 resolution, each
highlighted cell also covers surrounding context. Grad-CAM shows
correlation, not causation, so we test the hypotheses with controlled
input changes (Method 2).
Results: The heatmap peak lies on the bird in all five images
(ratio 2.2-2.9, mean 2.56 > 1). However, only 19-38% of the total
energy falls on the bird; 62-81% lies on the surrounding background.

## Method 2: Bird vs. background isolation (Experiment A)
What: Each image is split into "bird only" (background replaced by
uniform gray) and "background only" (bird removed by inpainting).
Hypothesis test: H1 predicts that background-only images keep the class
signal; H3 predicts that only the bird carries it.

Results:
- Background only (no bird visible): the model still predicts with high
  confidence according to the background type in 5/5 images
  (water: P(waterbird) = 0.98-0.99; land: 0.00-0.02).
- Bird only: Tern, Pelican and Warbler keep the correct class; Gull and
  Albatross are still classified as landbird (P(waterbird) = 0.00).

Interpretation: The model has learned the background as a class feature:
it outputs "waterbird" for an image of water with no bird at all
(supports H1). At the same time, the Gull and Albatross alone do not
provide enough evidence for "waterbird", so the bird features of these
two species are weak for this model.

## Method 3: Background swap as a 5x5 factorial experiment (Experiment B)
What: Every bird is pasted onto every bird-free background (25 images).
P(waterbird) is analysed with a two-way ANOVA on the log-odds
(factors: bird, background).

Results:
- Prediction agrees with the bird type in 19/25 and with the background
  type in 17/25 composites. In the 14 bird/background conflict cases it
  follows the background in 6/14.
- Tern, Pelican and Warbler keep their class on every background.
- Gull and Albatross flip with the background: on water they become
  correctly "waterbird" (P = 0.98 / 0.98 and 0.87 / 0.91), on land
  "landbird" (P <= 0.04).
- ANOVA: bird eta^2 = 75.8% (F = 89.4, p = 9.8e-11); background
  eta^2 = 20.8% (F = 24.5, p = 1.2e-6); residual 3.4%.

Interpretation: The bird is the main factor, but the background has a
large and highly significant causal effect on the output (21% of the
variance), although it should have none. Moving the misclassified birds
onto water removes the error, so the background is the direct cause of
the customer's failures.

## Method 4: Dose-response experiment (gradual background change)
What: Each bird is pasted onto a background that is blended from land
(0%) to water (100%) in 10% steps; the bird pixels stay identical.
Each point is the mean over all 3 land x 2 water background pairs.
The switch point is the smallest water share with mean P(waterbird) >= 0.5.

Results:
| Bird              | Type      | P(w) at 0% | P(w) at 100% | Switch point |
|-------------------|-----------|-----------:|-------------:|-------------:|
| Cape May Warbler  | landbird  | 0.00       | 0.06         | never        |
| Common Tern       | waterbird | 0.99       | 1.00         | 0%           |
| Slaty-backed Gull | waterbird | 0.00       | 0.98         | 60%          |
| Sooty Albatross   | waterbird | 0.01       | 0.89         | 70%          |
| White Pelican     | waterbird | 1.00       | 1.00         | 0%           |

Interpretation: For the Gull and the Albatross, P(waterbird) rises
monotonically from ~0 to ~0.9-1.0 only because the background contains
more water. This is a direct causal dose-response relationship between
the amount of water and the model's decision. The Warbler also drifts
towards "waterbird" (0.00 -> 0.06), i.e. the background shifts the
output even for a bird with strong class features.

## Robustness check: preprocessing
The checkpoint stores only the normalisation, not the resize/crop used in
training. The customer images were also evaluated with the standard
Waterbirds evaluation transform (resize 256 + center crop 224) and with a
horizontal flip. All five predictions are identical under all three
variants (Gull P(waterbird) <= 0.06), so the findings do not depend on the
preprocessing choice.