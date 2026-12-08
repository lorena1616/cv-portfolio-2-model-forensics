# Assignment 1: Model forensics

We investigated a ResNet-18 model that classifies waterbirds and landbirds.
The internal evaluation reported 99% accuracy for waterbirds and 98% for
landbirds, but the model misclassifies two of the five customer examples.
Our aim was to explain those failures without changing or retraining the model.

## What we found

The model uses both the bird and its surroundings. The Tern, Pelican and
Warbler keep their predicted class across all five tested backgrounds.
The Gull and Albatross behave differently: placing the same bird on water
changes an incorrect landbird prediction into a correct waterbird prediction.
This supports a background shortcut for these two examples, rather than a
claim that the model always ignores the bird.

| Experiment | Main result |
| --- | --- |
| Original images | 3/5 correct; both errors are waterbirds on land |
| Bird-removed images | Outputs follow the scene type in 5/5; the Pelican reflection remains |
| Blank controls | Plain gray and the bird-only fill colour both receive about 99.89% landbird confidence |
| Background swaps | Gull and Albatross flip class; background accounts for 20.8% of variance in the clipped-log-odds ANOVA |
| Gradual background blend | Gull and Albatross switch at 60% and 70% water, respectively |
| Colour changes | Scene structure matters beyond a simple blue-colour cue |
| Evaluation-shift simulation | Composite-based waterbird accuracy is 97.5% at 95% typical backgrounds, versus 75% at 50% |

A landbird prediction on gray does not demonstrate that the model recognised
land. The swaps provide stronger evidence that scene context affects the
misclassified birds. The evaluation-shift simulation illustrates how a
correlated test set could hide this behaviour; the actual internal test set
was not available, so its composition remains unknown.

These findings apply to five scenes, including just one landbird and two
water backgrounds. The composites reuse those scenes. ANOVA p-values should
not be treated as evidence about a wider population.

## Reports and files

| Task | Report |
| --- | --- |
| 1: Inspection and hypotheses (5 points) | [Predictions, observations and hypotheses](task-1/README.md) |
| 2: Forensic analysis (6 points) | [Methods, controls, results and interpretation](task-2/README.md) |
| 3: Diagnosis and verification (4 points) | [Conclusions and limitations](task-3/README.md) |

The analysis is implemented in `assignment1_model_forensics.py`.
`waterbirds_model.py` is the supplied model loader. Results are organised as follows:

```text
images/            Five customer images
models/            Checkpoint provenance and verification details
task-1/figures/    Original predictions and figure
task-2/results/    Experiment CSVs, figures and cached bird masks
task-3/summary.txt Generated summary of the evidence
tests/             Unit and regression tests
```

## Run the analysis

Place the lecturer's `waterbirds_erm_resnet18_biased.pt` next to the analysis
script. The checkpoint stays local; its expected hash is in
[models/README.md](models/README.md).

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python assignment1_model_forensics.py
```

If the environment is already active, start with the tests or the analysis
command. Use `python assignment1_model_forensics.py --show` to display the
figures as well as saving them.

The script regenerates the outputs in the folders above. Bird masks are
cached, so the segmentation model only needs to run when a mask is missing.
Random steps use seed 42. On Windows, close any result images before rerunning.
If a viewer prevents a figure from being replaced, the script saves a new
file with a unique name and prints its path. The report's image link will
still refer to the original until that filename can be updated.

## References

- Sagawa et al. (2020). *Distributionally Robust Neural Networks for Group Shifts.* ICLR.
- Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
- Zeiler and Fergus (2014). *Visualizing and Understanding Convolutional Networks.* ECCV.
- Reinhard et al. (2001). *Color Transfer between Images.* IEEE CG&A.
