# Task 1 - Initial Inspection and Hypothesis Formation

[Back to overview](../README.md) | Next: [Task 2 - Forensic analysis](../task-2/README.md)

## Model predictions on the customer images

![Predictions](figures/task1_predictions.png)

| Image | True class | Background | Prediction | P(waterbird) |
|---|---|---|---|---:|
| Cape May Warbler | landbird | land | landbird | 0.00 |
| Common Tern | waterbird | water | waterbird | 1.00 |
| Slaty-backed Gull | waterbird | land | **landbird** | 0.00 |
| Sooty Albatross | waterbird | land | **landbird** | 0.00 |
| White Pelican | waterbird | water | waterbird | 1.00 |

Ground truth follows from the species in the file name; the background type
was determined by visual inspection. Table: [`figures/task1_predictions.csv`](figures/task1_predictions.csv).

## Observations

- The model is correct on 3/5 customer images, but its prediction matches
  the *background* type (water vs. land) in 5/5 images.
- Both errors are waterbirds photographed on a land background
  (Slaty-backed Gull over vegetation, Sooty Albatross on a rocky nest);
  both are classified as "landbird".
- The correct predictions are all cases where bird type and background
  agree (warbler in a tree, tern and pelican on water).
- The model outputs a probability of ~1.00 for every image, including the
  wrong ones, i.e. it is highly overconfident.
- Checkpoint metadata: "ERM on Waterbirds training split". Standard ERM
  minimises the average loss and does not account for subgroups.

## Hypotheses

H1 - Spurious correlation (background shortcut):
The model may rely on the background (water vs. land) when bird features
are insufficient. In the Waterbirds training data, bird type and
background are strongly correlated, so the background is an easier
predictive feature than the bird's shape or plumage.

H2 - Misleading internal evaluation:
The internal test data may follow the same bird/background correlation as
the training data. Most test images belong to the "majority" groups
(waterbird on water, landbird on land), where the shortcut works, so the
average per-class accuracy (99% / 98%) hides the failure on the rare
"minority" groups (waterbird on land, landbird on water) that occur more
often in the customer's real-world use.

H3 - Alternative explanation (to be tested and possibly rejected):
The errors are caused by properties of the bird itself (e.g. flight pose,
dark plumage, small bird size in the image) or by a general domain shift
between the training images and real photographs, not by the background.

## Testable predictions

- If H1 is true: saliency maps (Grad-CAM) highlight background regions;
  masking the bird barely changes the prediction; placing the same bird
  on a water vs. land background flips the prediction.
- If H3 is true: the prediction follows the bird, so masking the
  background or swapping it does not change the output.
- If H2 is true: accuracy computed per group (bird type x background)
  is high for majority groups and low for minority groups.
