"""
Assignment 1 - Model Forensics of a Waterbirds Classifier
=========================================================

Systematic forensic analysis of the provided ResNet-18 model
("waterbirds_erm_resnet18_biased.pt") that classifies birds as
landbird / waterbird.

Pipeline
--------
Task 1  Initial inspection
        1. Predictions on the five customer images.
Task 2  Forensic analysis (visual + quantitative + controlled experiments)
        2. Grad-CAM with energy-on-bird ratio (bird masks from Mask R-CNN).
        3. Experiment A - bird only vs. background only.
        4. Experiment B - 5x5 background swap + two-way ANOVA.
        5. Experiment C - dose-response (land -> water background blend).
        6. Occlusion sensitivity (model-agnostic, finer than Grad-CAM).
        7. Evaluation-shift simulation - expected accuracy as a function of
           how often birds appear on their typical background (tests H2).
        8. Experiment D - colour vs. texture of the background.
        9. Experiment E - colour control: 60 independent random colour
           backgrounds with a permutation test.
       10. Robustness check - predictions under alternative preprocessing.
Task 3  Diagnosis
       11. Summary of the key numbers written to task-3/summary.txt.

Outputs
-------
task-1/figures/   predictions on the customer images
task-2/results/   figures, CSV tables and cached bird masks of all methods
task-3/summary.txt key evidence used for the diagnosis

Usage
-----
    python assignment1_model_forensics.py            # run everything
    python assignment1_model_forensics.py --show     # also open the figures

Requirements: torch, torchvision, numpy, matplotlib, pillow,
opencv-python, scipy. The files waterbirds_model.py, the checkpoint and
the images/ folder must be in the same directory as this script.
"""
from __future__ import annotations

import argparse
import csv
import os
import tempfile
from itertools import product
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats
from torchvision import transforms

from waterbirds_model import CLASS_NAMES, load_model

# =============================================================================
# Configuration
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT = BASE_DIR / "waterbirds_erm_resnet18_biased.pt"
IMAGE_DIR = BASE_DIR / "images"
TASK1_DIR = BASE_DIR / "task-1" / "figures"     # Task 1 outputs
RESULTS_DIR = BASE_DIR / "task-2" / "results"   # Task 2 figures and tables
TASK3_DIR = BASE_DIR / "task-3"                 # Task 3 evidence summary
MASK_DIR = RESULTS_DIR / "masks"

IMG_SIZE = 224
GRAY = np.array([124, 116, 104], dtype=np.uint8)   # ImageNet mean colour
ALPHAS = np.linspace(0, 1, 11)                     # water share 0%..100%
OCC_PATCH, OCC_STRIDE = 32, 8                      # occlusion window (pixels)

# Ground truth from the species name; background type from visual inspection.
IMAGES = {
    "Cape_May_Warbler_0048_162915.jpg":  {"label": "landbird",  "background": "land"},
    "Common_Tern_0067_149540.jpg":       {"label": "waterbird", "background": "water"},
    "Slaty_Backed_Gull_0079_796020.jpg": {"label": "waterbird", "background": "land"},
    "Sooty_Albatross_0036_796387.jpg":   {"label": "waterbird", "background": "land"},
    "White_Pelican_0076_96427.jpg":      {"label": "waterbird", "background": "water"},
}
BG_TO_CLASS = {"water": "waterbird", "land": "landbird"}

# ImageNet normalisation, as stored in the checkpoint metadata.
NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
TO_TENSOR = transforms.ToTensor()


# =============================================================================
# General helpers
# =============================================================================
def short(name: str) -> str:
    """'Slaty_Backed_Gull_0079_796020.jpg' -> 'Slaty Backed Gull'."""
    return name.split("_0")[0].replace("_", " ")


def load_image(name: str) -> Image.Image:
    """Load an image and resize it to 224x224 without cropping, so that the
    whole scene (bird and background) stays visible to the model."""
    image = Image.open(IMAGE_DIR / name).convert("RGB")
    return image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


def to_input(image, device) -> torch.Tensor:
    """PIL image or uint8 array (224x224x3) -> normalised 1x3x224x224 tensor."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    return NORMALIZE(TO_TENSOR(image)).unsqueeze(0).to(device)


@torch.no_grad()
def predict(model, image, device) -> tuple[str, np.ndarray]:
    """Return (predicted class name, softmax probabilities [P(land), P(water)])."""
    probs = torch.softmax(model(to_input(image, device)), dim=1)[0].cpu().numpy()
    return CLASS_NAMES[int(probs.argmax())], probs


def save_csv(rows: list[dict], filename: str, folder: Path | None = None) -> None:
    """Write a list of dicts as CSV (default folder: task-2/results)."""
    with open((folder or RESULTS_DIR) / filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, filename: str, folder: Path | None = None) -> Path:
    """Render to a fresh file, then replace the output after a complete save."""
    target = (folder or RESULTS_DIR) / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    # Avoid Pillow opening an existing PNG in w+b mode on Windows. Close
    # the temporary handle before Matplotlib opens it, then replace atomically.
    fd, temporary = tempfile.mkstemp(prefix=f"{target.stem}_", suffix=".png", dir=target.parent)
    os.close(fd)
    retain_temporary = False
    try:
        fig.savefig(temporary, format="png", dpi=150, bbox_inches="tight")
        try:
            os.replace(temporary, target)
        except OSError as exc:
            if not isinstance(exc, PermissionError) and exc.errno != 22:
                raise
            # Windows viewers can deny replacement of an open PNG. Keep the
            # completed render instead of losing it or aborting the analysis.
            retain_temporary = True
            print(f"WARNING: Could not replace {target}: {exc}\n"
                  f"  New figure saved to {temporary}\n"
                  "  The original figure is unchanged. Close its viewer and rerun "
                  "to refresh the filename linked by the report.")
            return Path(temporary)
        return target
    except OSError as exc:
        raise OSError(
            f"Could not save figure to {target}. Close any app holding this "
            "output file open and check folder write access. "
            f"Original error: {exc}"
        ) from exc
    finally:
        if not retain_temporary:
            Path(temporary).unlink(missing_ok=True)


# =============================================================================
# Bird segmentation and image manipulation
# =============================================================================
_SEGMENTER = None  # loaded once, on first use


def segment_bird(image: Image.Image, device, cache: Path,
                 score_threshold: float = 0.5) -> np.ndarray | None:
    """
    Binary 224x224 bird mask (True = bird) from a COCO-pretrained Mask R-CNN.
    The segmenter is independent of the model under investigation. Masks are
    cached as PNG files so they are computed once and can be inspected.
    Returns None if no bird is detected.
    """
    if cache.exists():
        return np.array(Image.open(cache).convert("L")) > 127

    global _SEGMENTER
    from torchvision.models.detection import (
        MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2)
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    if _SEGMENTER is None:
        _SEGMENTER = maskrcnn_resnet50_fpn_v2(weights=weights).to(device).eval()
    bird_id = weights.meta["categories"].index("bird")

    with torch.no_grad():
        out = _SEGMENTER([TO_TENSOR(image).to(device)])[0]

    is_bird = out["labels"] == bird_id
    keep = is_bird & (out["scores"] >= score_threshold)
    if keep.sum() == 0 and is_bird.any():          # fall back to best bird
        keep = torch.zeros_like(is_bird)
        keep[torch.nonzero(is_bird)[0]] = True
    if keep.sum() == 0:
        return None

    mask = (out["masks"][keep, 0] > 0.5).any(dim=0).cpu().numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask * 255).astype(np.uint8)).save(cache)
    return mask


def get_bird_mask(name: str, device) -> np.ndarray:
    """Bird mask for one of the five customer images."""
    mask = segment_bird(load_image(name), device,
                        MASK_DIR / f"{Path(name).stem}_mask.png")
    if mask is None:
        raise RuntimeError(f"No bird found in {name}; create the mask manually.")
    return mask


def remove_bird(image: Image.Image, mask: np.ndarray) -> np.ndarray:
    """Fill the (dilated) bird region with surrounding background (inpainting)."""
    dilated = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((15, 15), np.uint8))
    return cv2.inpaint(np.array(image), dilated, 7, cv2.INPAINT_TELEA)


def paste_bird(bird_image: Image.Image, mask: np.ndarray,
               background: np.ndarray) -> np.ndarray:
    """Paste the bird pixels onto a background at the same position."""
    out = background.copy()
    out[mask] = np.array(bird_image)[mask]
    return out


def blend(land_bg: np.ndarray, water_bg: np.ndarray, alpha: float) -> np.ndarray:
    """Pixel-wise mix: alpha = 0 -> land only, alpha = 1 -> water only."""
    mix = (1 - alpha) * land_bg.astype(float) + alpha * water_bg.astype(float)
    return mix.astype(np.uint8)


# =============================================================================
# Grad-CAM
# =============================================================================
class GradCAM:
    """
    Grad-CAM (Selvaraju et al., 2017): feature maps of `layer` are weighted
    by the average gradient of the target class score; the positive part of
    the weighted sum shows which regions increase that score.
    """

    def __init__(self, model, layer):
        self.model = model
        self.activations = None
        self.gradients = None
        layer.register_forward_hook(self._save_activation)
        layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x: torch.Tensor, target_class: int) -> np.ndarray:
        self.model.zero_grad()
        self.model(x)[0, target_class].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear",
                            align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).cpu().numpy()


# =============================================================================
# Task 1 - Initial inspection
# =============================================================================
def task1_predictions(model, device, data) -> list[dict]:
    """Predictions on the original customer images."""
    rows = []
    fig, axes = plt.subplots(1, len(data), figsize=(4 * len(data), 4.8))
    for ax, (name, d) in zip(axes, data.items()):
        pred, probs = predict(model, d["image"], device)
        rows.append({"image": short(name), "true": d["label"],
                     "background": d["bg_type"], "predicted": pred,
                     "p_waterbird": round(float(probs[1]), 3)})
        ax.imshow(d["image"])
        ax.axis("off")
        ax.set_title(f"{short(name)}\nTrue: {d['label']}\n"
                     f"Pred: {pred} ({probs.max():.2f})", fontsize=10,
                     color="green" if pred == d["label"] else "red")
    fig.suptitle("Task 1 - Model predictions on the customer images", fontsize=13)
    save_figure(fig, "task1_predictions.png", TASK1_DIR)
    save_csv(rows, "task1_predictions.csv", TASK1_DIR)

    print("\n[Task 1] Predictions on customer images")
    print(f"{'Image':20s} {'True':10s} {'Background':10s} {'Pred':10s} {'P(water)':>8s}")
    for r in rows:
        print(f"{r['image']:20s} {r['true']:10s} {r['background']:10s} "
              f"{r['predicted']:10s} {r['p_waterbird']:8.2f}")
    return rows


# =============================================================================
# Task 2 - Forensic analysis
# =============================================================================
def task2_gradcam(model, device, data) -> list[dict]:
    """
    Grad-CAM for the predicted class and the energy-on-bird ratio:
    (share of Grad-CAM energy on bird pixels) / (share of image covered by
    the bird). Ratio 1 = no more focus on the bird than on a random region.
    """
    gradcam = GradCAM(model, model.layer4)
    rows = []
    fig, axes = plt.subplots(3, len(data), figsize=(3.6 * len(data), 11))

    for col, (name, d) in enumerate(data.items()):
        pred, probs = predict(model, d["image"], device)
        cam = gradcam(to_input(d["image"], device), int(probs.argmax()))
        area = float(d["mask"].mean())
        energy = float(cam[d["mask"]].sum() / (cam.sum() + 1e-8))
        rows.append({"image": short(name), "predicted": pred,
                     "bird_area": round(area, 3),
                     "cam_energy_on_bird": round(energy, 3),
                     "ratio": round(energy / area, 2)})

        axes[0, col].imshow(d["image"])
        axes[0, col].set_title(f"{short(name)}\nPred: {pred} ({probs.max():.2f})",
                               fontsize=10,
                               color="green" if pred == d["label"] else "red")
        axes[1, col].imshow(d["mask"], cmap="gray")
        axes[1, col].set_title(f"Bird mask (area {area:.0%})", fontsize=10)
        axes[2, col].imshow(d["image"])
        axes[2, col].imshow(cam, cmap="jet", alpha=0.5)
        axes[2, col].contour(d["mask"], levels=[0.5], colors="white", linewidths=1)
        axes[2, col].set_title(f"Grad-CAM ({pred})\nenergy on bird {energy:.0%}",
                               fontsize=10)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Task 2 - Grad-CAM: which regions drive the prediction?",
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, "task2_gradcam.png")
    save_csv(rows, "task2_gradcam.csv")

    print("\n[Task 2] Grad-CAM energy on bird")
    print(f"{'Image':20s} {'Bird area':>9s} {'CAM on bird':>11s} {'Ratio':>6s}")
    for r in rows:
        print(f"{r['image']:20s} {r['bird_area']:9.1%} "
              f"{r['cam_energy_on_bird']:11.1%} {r['ratio']:6.2f}")
    return rows


def task2_blank_controls(model, device) -> list[dict]:
    """Test class preference without a bird or any land/water scene."""
    rows = []
    for name, colour in [("neutral gray 128", np.array([128, 128, 128], dtype=np.uint8)),
                         ("bird-only fill colour", GRAY)]:
        image = np.broadcast_to(colour, (IMG_SIZE, IMG_SIZE, 3)).copy()
        pred, probs = predict(model, image, device)
        rows.append({"control": name, "rgb": "/".join(map(str, colour)),
                     "predicted": pred, "p_landbird": float(probs[0]),
                     "p_waterbird": float(probs[1])})
    save_csv(rows, "task2_blank_controls.csv")
    print("\n[Task 2] Blank controls (no bird or scene; not accuracy measurements)")
    for row in rows:
        print(f"  {row['control']}: {row['predicted']}, P(landbird)={row['p_landbird']:.6f}")
    return rows


def task2_isolation(model, device, data) -> list[dict]:
    """Experiment A - original vs. bird only (gray) vs. background only."""
    conditions = ["original", "bird only", "background only"]
    rows = []
    fig, axes = plt.subplots(3, len(data), figsize=(3.6 * len(data), 11))

    for col, (name, d) in enumerate(data.items()):
        bird_only = np.where(d["mask"][..., None], np.array(d["image"]), GRAY)
        inputs = [np.array(d["image"]), bird_only, d["background"]]
        for row, (cond, img) in enumerate(zip(conditions, inputs)):
            pred, probs = predict(model, img, device)
            rows.append({"image": short(name), "condition": cond,
                         "true_bird": d["label"], "background": d["bg_type"],
                         "predicted": pred,
                         "p_waterbird": round(float(probs[1]), 3)})
            axes[row, col].imshow(img)
            axes[row, col].axis("off")
            axes[row, col].set_title(
                f"{short(name)} - {cond}\nPred: {pred} (P water={probs[1]:.2f})",
                fontsize=9, color="green" if pred == d["label"] else "red")
    fig.suptitle("Experiment A - is the decision based on the bird "
                 "or on the background?", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, "task2_expA_isolation.png")
    save_csv(rows, "task2_expA_isolation.csv")

    print("\n[Task 2] Experiment A - bird only vs. background only")
    for cond in conditions:
        sub = [r for r in rows if r["condition"] == cond]
        n_bird = sum(r["predicted"] == r["true_bird"] for r in sub)
        n_bg = sum(r["predicted"] == BG_TO_CLASS[r["background"]] for r in sub)
        print(f"  {cond:16s}: = bird type {n_bird}/{len(sub)}, "
              f"= background type {n_bg}/{len(sub)}")
    return rows


def two_way_anova(p_water: np.ndarray) -> list[dict]:
    """
    Two-way ANOVA without replication on the log-odds of P(waterbird).
    Rows = bird, columns = background. Log-odds are used because
    probabilities saturate at 0 and 1.
    """
    p = np.clip(p_water, 1e-6, 1 - 1e-6)
    y = np.log(p / (1 - p))
    r, c = y.shape
    grand = y.mean()
    ss_bird = c * ((y.mean(axis=1) - grand) ** 2).sum()
    ss_bg = r * ((y.mean(axis=0) - grand) ** 2).sum()
    ss_total = ((y - grand) ** 2).sum()
    ss_res = ss_total - ss_bird - ss_bg
    df_res = (r - 1) * (c - 1)
    ms_res = ss_res / df_res

    results = []
    for factor, ss, df in [("bird", ss_bird, r - 1), ("background", ss_bg, c - 1)]:
        f_stat = (ss / df) / ms_res
        results.append({"factor": factor, "sum_sq": round(ss, 2), "df": df,
                        "F": round(f_stat, 2),
                        "p_value": float(f"{stats.f.sf(f_stat, df, df_res):.2e}"),
                        "eta_squared": round(ss / ss_total, 3)})
    results.append({"factor": "residual", "sum_sq": round(ss_res, 2), "df": df_res,
                    "F": "", "p_value": "", "eta_squared": round(ss_res / ss_total, 3)})
    return results


def task2_background_swap(model, device, data) -> tuple[list[dict], list[dict]]:
    """Experiment B - every bird on every bird-free background (5 x 5)."""
    names = list(data)
    p_water = np.zeros((len(names), len(names)))
    rows = []
    for i, bird in enumerate(names):
        for j, bg in enumerate(names):
            img = paste_bird(data[bird]["image"], data[bird]["mask"],
                             data[bg]["background"])
            pred, probs = predict(model, img, device)
            p_water[i, j] = probs[1]
            rows.append({"bird": short(bird), "bird_type": data[bird]["label"],
                         "background": short(bg),
                         "background_type": data[bg]["bg_type"],
                         "predicted": pred,
                         "p_waterbird": round(float(probs[1]), 3)})

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(p_water, cmap="coolwarm", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{short(n)}\n({data[n]['bg_type']})" for n in names],
                       rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{short(n)} ({data[n]['label']})" for n in names],
                       fontsize=9)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{p_water[i, j]:.2f}", ha="center", va="center")
    ax.set_xlabel("Background taken from image")
    ax.set_ylabel("Bird")
    fig.colorbar(im, label="P(waterbird)")
    ax.set_title("Experiment B - P(waterbird) after background swap")
    save_figure(fig, "task2_expB_background_swap.png")

    anova = two_way_anova(p_water)
    save_csv(rows, "task2_expB_background_swap.csv")
    save_csv(anova, "task2_expB_anova.csv")

    conflict = [r for r in rows if BG_TO_CLASS[r["background_type"]] != r["bird_type"]]
    n_bg = sum(r["predicted"] == BG_TO_CLASS[r["background_type"]] for r in conflict)
    print("\n[Task 2] Experiment B - background swap (25 composites)")
    print(f"  conflict cases following the background: {n_bg}/{len(conflict)}")
    print(f"  {'Factor':12s} {'SS':>9s} {'df':>3s} {'F':>8s} {'p-value':>10s} {'eta^2':>6s}")
    for a in anova:
        print(f"  {a['factor']:12s} {a['sum_sq']:9.2f} {a['df']:3d} {str(a['F']):>8s} "
              f"{str(a['p_value']):>10s} {a['eta_squared']:6.1%}")
    return rows, anova


def task2_dose_response(model, device, data) -> list[dict]:
    """
    Experiment C - blend each background from land (0%) to water (100%)
    while the bird stays identical; average over all land x water pairs.
    Switch point = smallest water share with mean P(waterbird) >= 0.5.
    """
    land = [n for n, d in data.items() if d["bg_type"] == "land"]
    water = [n for n, d in data.items() if d["bg_type"] == "water"]
    pairs = list(product(land, water))
    summary = []

    fig, ax = plt.subplots(figsize=(9, 6))
    for bird, d in data.items():
        p = np.zeros((len(pairs), len(ALPHAS)))
        for k, (l_bg, w_bg) in enumerate(pairs):
            for j, a in enumerate(ALPHAS):
                bg = blend(data[l_bg]["background"], data[w_bg]["background"], a)
                _, probs = predict(model, paste_bird(d["image"], d["mask"], bg), device)
                p[k, j] = probs[1]
        mean = p.mean(axis=0)
        above = np.nonzero(mean >= 0.5)[0]
        summary.append({"bird": short(bird), "bird_type": d["label"],
                        "p_water_at_0": round(float(mean[0]), 3),
                        "p_water_at_100": round(float(mean[-1]), 3),
                        "switch_point": f"{ALPHAS[above[0]]:.0%}" if len(above) else "never"})

        style = "-" if d["label"] == "waterbird" else "--"
        ax.plot(ALPHAS * 100, mean, style, marker="o",
                label=f"{short(bird)} ({d['label']})")
        ax.fill_between(ALPHAS * 100, p.min(axis=0), p.max(axis=0), alpha=0.15)

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("Share of water in the background (%)")
    ax.set_ylabel(f"P(waterbird) - mean over {len(pairs)} land/water pairs")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("Experiment C - same bird, gradually more water in the background")
    ax.legend(loc="center right", fontsize=9)
    save_figure(fig, "task2_expC_dose_response.png")
    save_csv(summary, "task2_expC_dose_response.csv")

    print("\n[Task 2] Experiment C - dose-response")
    print(f"  {'Bird':20s} {'P(w) @0%':>9s} {'P(w) @100%':>10s} {'Switch':>7s}")
    for s in summary:
        print(f"  {s['bird']:20s} {s['p_water_at_0']:9.2f} "
              f"{s['p_water_at_100']:10.2f} {s['switch_point']:>7s}")
    return summary


def task2_occlusion(model, device, data) -> list[dict]:
    """
    Occlusion sensitivity (Zeiler & Fergus, 2014): a gray patch slides over
    the image and the drop in the log-odds of the predicted class is
    recorded. Unlike Grad-CAM it uses only inputs and outputs, and its
    resolution is set by the stride (8 px) instead of the 7x7 feature map.
    Log-odds are used because probabilities saturate at ~1.00.
    """
    rows = []
    fig, axes = plt.subplots(2, len(data), figsize=(3.6 * len(data), 8.6))
    positions = range(0, IMG_SIZE - OCC_PATCH + 1, OCC_STRIDE)

    for col, (name, d) in enumerate(data.items()):
        img = np.array(d["image"])
        pred, probs = predict(model, img, device)
        k = int(probs.argmax())
        sign = 1 if k == 1 else -1
        base = sign * _logodds(model, [img], device)[0]

        heat = np.zeros((IMG_SIZE, IMG_SIZE))
        count = np.zeros((IMG_SIZE, IMG_SIZE))
        batch, coords = [], []
        for y in positions:
            for x in positions:
                occluded = img.copy()
                occluded[y:y + OCC_PATCH, x:x + OCC_PATCH] = GRAY
                batch.append(to_input(occluded, device))
                coords.append((y, x))
        with torch.no_grad():
            logits = model(torch.cat(batch))
            out = (logits[:, k] - logits[:, 1 - k]).cpu().numpy()
        drops = base - out
        for (y, x), drop in zip(coords, drops):
            heat[y:y + OCC_PATCH, x:x + OCC_PATCH] += drop
            count[y:y + OCC_PATCH, x:x + OCC_PATCH] += 1
        heat = np.clip(heat / np.maximum(count, 1), 0, None)  # keep evidence FOR the class

        area = float(d["mask"].mean())
        share = float(heat[d["mask"]].sum() / (heat.sum() + 1e-8))
        rows.append({"image": short(name), "predicted": pred,
                     "bird_area": round(area, 3),
                     "occlusion_share_on_bird": round(share, 3),
                     "ratio": round(share / area, 2)})

        axes[0, col].imshow(img)
        axes[0, col].set_title(f"{short(name)}\nPred: {pred} ({probs.max():.2f})",
                               fontsize=10,
                               color="green" if pred == d["label"] else "red")
        axes[1, col].imshow(img)
        axes[1, col].imshow(heat, cmap="jet", alpha=0.5)
        axes[1, col].contour(d["mask"], levels=[0.5], colors="white", linewidths=1)
        axes[1, col].set_title(f"Occlusion ({pred})\nevidence on bird {share:.0%}",
                               fontsize=10)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Occlusion sensitivity: which regions does the decision depend on?",
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=3)
    save_figure(fig, "task2_occlusion.png")
    save_csv(rows, "task2_occlusion.csv")

    print("\n[Task 2] Occlusion sensitivity - evidence on bird")
    print(f"  {'Image':20s} {'Bird area':>9s} {'Evidence on bird':>17s} {'Ratio':>6s}")
    for r in rows:
        print(f"  {r['image']:20s} {r['bird_area']:9.1%} "
              f"{r['occlusion_share_on_bird']:17.1%} {r['ratio']:6.2f}")
    return rows


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% confidence interval for a proportion k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def task2_evaluation_shift(swap_rows: list[dict], preds: list[dict]) -> dict:
    """
    Evaluation-shift simulation (tests H2 with the provided data only).

    The 25 background-swap composites give the model's accuracy in each
    group (bird type x background type). If a test set contains a share
    rho of birds on their TYPICAL background (waterbird on water, landbird
    on land), its expected per-class accuracy is
        acc_class(rho) = rho * acc(typical group) + (1 - rho) * acc(atypical group).
    Sweeping rho shows how strongly the reported accuracy depends on the
    bird/background correlation of the evaluation data. These reused scenes
    support descriptive results, not population confidence intervals.
    """
    groups = {}
    for r in swap_rows:
        g = (r["bird_type"], r["background_type"])
        k, n = groups.get(g, (0, 0))
        groups[g] = (k + (r["predicted"] == r["bird_type"]), n + 1)

    typical_bg = {"waterbird": "water", "landbird": "land"}
    other_bg = {"waterbird": "land", "landbird": "water"}
    group_rows = []
    for (bird, bg), (k, n) in sorted(groups.items()):
        group_rows.append({"group": f"{bird} on {bg}",
                           "type": "typical" if typical_bg[bird] == bg else "atypical",
                           "n_composites": n, "correct": int(k),
                           "accuracy": round(k / n, 3)})
    save_csv(group_rows, "task2_evaluation_shift_groups.csv")

    def acc(bird, bg):
        k, n = groups[(bird, bg)]
        return k / n

    rho = np.linspace(0, 1, 101)

    def curve(bird):
        return (rho * acc(bird, typical_bg[bird])
                + (1 - rho) * acc(bird, other_bg[bird]))

    curves = {b: curve(b) for b in typical_bg}
    overall = np.mean([curves[b] for b in typical_bg], axis=0)
    marks = {"balanced test set": 0.5,
             "~95% typical (Waterbirds training, Sagawa et al. 2020)": 0.95}

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for bird, c in curves.items():
        ax.plot(rho * 100, c, "--", label=f"{bird} accuracy")
    ax.plot(rho * 100, overall, "k-", linewidth=2, label="mean class accuracy")
    for label, r in marks.items():
        i = int(round(r * 100))
        ax.axvline(r * 100, color="gray", linestyle=":", linewidth=1)
        ax.annotate(f"{label}\n{overall[i]:.0%}", (r * 100, overall[i]),
                    textcoords="offset points", xytext=(-10, -38), ha="right",
                    fontsize=8, arrowprops={"arrowstyle": "-", "color": "gray"})
    # Customer classes have different typical shares; keep this comparison
    # separate from curves that assume the SAME share within each class.
    n_ok = sum(r["predicted"] == r["true"] for r in preds)
    customer_rows = []
    for bird in typical_bg:
        subset = [r for r in preds if r["true"] == bird]
        share = np.mean([r["background"] == typical_bg[bird] for r in subset])
        estimate = share * acc(bird, typical_bg[bird]) + (1 - share) * acc(bird, other_bg[bird])
        observed = np.mean([r["predicted"] == bird for r in subset])
        customer_rows.append({"class": bird, "n_images": len(subset),
                              "typical_share": float(share),
                              "composite_based_accuracy": float(estimate),
                              "observed_accuracy": float(observed)})
    save_csv(customer_rows, "task2_evaluation_shift_customer.csv")
    ax.set_xlabel("Typical-background share within each class (same share for both classes, %)")
    ax.set_ylabel("Expected accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Evaluation shift: the same model looks better the more the\n"
                 "test data follow the training correlation")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save_figure(fig, "task2_evaluation_shift.png")

    points = []
    for r in [0.5, 0.95, 1.0]:
        i = int(round(r * 100))
        points.append({"typical_share": round(r, 2),
                       "waterbird_accuracy": round(float(curves["waterbird"][i]), 3),
                       "landbird_accuracy": round(float(curves["landbird"][i]), 3),
                       "expected_accuracy": round(float(overall[i]), 3)})
    save_csv(points, "task2_evaluation_shift_curve.csv")

    print("\n[Task 2] Evaluation shift - group accuracy of the 25 swap composites")
    print(f"  {'Group':22s} {'Type':9s} {'n':>3s} {'Acc':>6s} (descriptive; reused scenes)")
    for g in group_rows:
        print(f"  {g['group']:22s} {g['type']:9s} {g['n_composites']:3d} "
              f"{g['accuracy']:6.0%}")
    print(f"  {'Typical share':>14s} {'Waterbird':>10s} {'Landbird':>9s} {'Mean':>6s}")
    for p in points:
        print(f"  {p['typical_share']:14.0%} {p['waterbird_accuracy']:10.1%} "
              f"{p['landbird_accuracy']:9.1%} {p['expected_accuracy']:6.1%}")
    estimated_customer = sum(r["n_images"] * r["composite_based_accuracy"] for r in customer_rows) / len(preds)
    print(f"  Customer composition: composite-based estimate {estimated_customer:.0%}; "
          f"observed {n_ok / len(preds):.0%}. Different scenes/composites are not interchangeable.")
    return {"groups": group_rows, "curve_points": points, "customer": customer_rows}


def _logodds(model, images: list[np.ndarray], device) -> np.ndarray:
    """log(P(waterbird) / P(landbird)) for a list of uint8 images."""
    with torch.no_grad():
        x = torch.cat([to_input(img, device) for img in images])
        logits = model(x)
    return (logits[:, 1] - logits[:, 0]).cpu().numpy()


def _lab_stats(images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std in LAB colour space over a set of images."""
    lab = np.concatenate([cv2.cvtColor(i, cv2.COLOR_RGB2LAB).reshape(-1, 3)
                          for i in images]).astype(float)
    return lab.mean(axis=0), lab.std(axis=0)


def colour_transfer(img: np.ndarray, target_mean, target_std) -> np.ndarray:
    """Give an image the colour statistics of another background type while
    keeping its texture (Reinhard et al., 2001: per-channel LAB transfer)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(float)
    mean, std = lab.reshape(-1, 3).mean(axis=0), lab.reshape(-1, 3).std(axis=0)
    lab = (lab - mean) / (std + 1e-6) * target_std + target_mean
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def task2_colour_texture(model, device, data) -> list[dict]:
    """
    Experiment D - which property of the background does the model use?

    Every bird is pasted onto every bird-free background in three versions:
      original      : texture and colour of the same type (water or land)
      grayscale     : texture only, colour removed
      colour-swapped: texture of one type with the colour statistics of the
                      other type (water texture coloured like land, and
                      vice versa)
    If the prediction follows the colour, the shortcut is mainly a colour
    cue; if it follows the texture, the model uses the scene structure.
    """
    names = list(data)
    water = [n for n in names if data[n]["bg_type"] == "water"]
    land = [n for n in names if data[n]["bg_type"] == "land"]
    stats = {"water": _lab_stats([data[n]["background"] for n in water]),
             "land": _lab_stats([data[n]["background"] for n in land])}
    other = {"water": "land", "land": "water"}

    def variants(bg_name):
        bg = data[bg_name]["background"]
        t = data[bg_name]["bg_type"]
        gray = np.repeat(cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
        return {"original": (bg, t),
                "grayscale": (gray, "none"),
                "colour-swapped": (colour_transfer(bg, *stats[other[t]]), other[t])}

    rows = []
    for bird in names:
        d = data[bird]
        for bg_name in names:
            for variant, (bg, colour) in variants(bg_name).items():
                lo = _logodds(model, [paste_bird(d["image"], d["mask"], bg)], device)[0]
                rows.append({"bird": short(bird), "bird_type": d["label"],
                             "texture": data[bg_name]["bg_type"], "colour": colour,
                             "variant": variant, "p_waterbird": round(float(1 / (1 + np.exp(-lo))), 3)})
    save_csv(rows, "task2_expD_colour_texture.csv")

    # Summary: mean P(waterbird) per texture x colour condition
    sensitive = {short(n) for n in names
                 if data[n]["label"] == "waterbird" and data[n]["bg_type"] == "land"}
    conditions = [("water", "water"), ("water", "none"), ("water", "land"),
                  ("land", "land"), ("land", "none"), ("land", "water")]
    labels = ["water texture\nwater colour", "water texture\nno colour",
              "water texture\nland colour", "land texture\nland colour",
              "land texture\nno colour", "land texture\nwater colour"]
    summary = []
    for tex, col in conditions:
        sel_all = [r["p_waterbird"] for r in rows if r["texture"] == tex and r["colour"] == col]
        sel_sens = [r["p_waterbird"] for r in rows if r["texture"] == tex
                    and r["colour"] == col and r["bird"] in sensitive]
        summary.append({"texture": tex, "colour": col,
                        "mean_p_waterbird_all": round(float(np.mean(sel_all)), 3),
                        "mean_p_waterbird_sensitive": round(float(np.mean(sel_sens)), 3)})
    save_csv(summary, "task2_expD_colour_texture_summary.csv")

    # Figure: example strip (most sensitive bird) + bar chart
    ex_bird = [n for n in names if short(n) in sensitive][0]
    ex_bgs = [water[0], land[0]]
    fig = plt.figure(figsize=(15, 8.5))
    for k, bg_name in enumerate(ex_bgs):
        for j, (variant, (bg, _)) in enumerate(variants(bg_name).items()):
            ax = fig.add_subplot(3, 6, k * 3 + j + 1)
            img = paste_bird(data[ex_bird]["image"], data[ex_bird]["mask"], bg)
            p = 1 / (1 + np.exp(-_logodds(model, [img], device)[0]))
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(f"{data[bg_name]['bg_type']} bg, {variant}\nP(water)={p:.2f}", fontsize=9)
    ax = fig.add_subplot(3, 1, (2, 3))
    x = np.arange(len(summary))
    ax.bar(x - 0.2, [s["mean_p_waterbird_sensitive"] for s in summary], 0.4,
           label=f"{' & '.join(sorted(sensitive))}")
    ax.bar(x + 0.2, [s["mean_p_waterbird_all"] for s in summary], 0.4, label="all five birds")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Mean P(waterbird)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.suptitle(f"Experiment D - colour or texture? (example: {short(ex_bird)})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, "task2_expD_colour_texture.png")

    print("\n[Task 2] Experiment D - colour vs. texture of the background")
    print(f"  {'Texture':8s} {'Colour':7s} {'P(w) all':>9s} {'P(w) ' + '/'.join(sorted(sensitive)):>36s}")
    for s_ in summary:
        print(f"  {s_['texture']:8s} {s_['colour']:7s} {s_['mean_p_waterbird_all']:9.2f} "
              f"{s_['mean_p_waterbird_sensitive']:36.2f}")
    return summary


def task2_synthetic_backgrounds(model, device, data, n: int = 60,
                                seed: int = 42, n_perm: int = 5000) -> list[dict]:
    """
    Experiment E - colour control with many independent random backgrounds.

    n synthetic backgrounds are drawn at random: a uniform colour with random
    hue, saturation and brightness plus a smooth noise texture. They contain
    colour but no water or land structure. If the shortcut were a simple
    colour cue ("blue -> waterbird"), P(waterbird) would rise with the
    background's blueness (-b* in LAB). For each bird the Spearman
    correlation between blueness and the log-odds of "waterbird" is tested
    with a permutation test; because the backgrounds are independent random
    draws, these p-values are valid for this population of backgrounds.
    """
    rng = np.random.default_rng(seed)
    backgrounds, blueness = [], []
    for _ in range(n):
        hsv = np.array([[[rng.uniform(0, 180), rng.uniform(60, 180), rng.uniform(90, 220)]]],
                       dtype=np.uint8)
        base = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(float)
        noise = cv2.GaussianBlur(rng.normal(0, 25, (IMG_SIZE, IMG_SIZE)), (0, 0), 3)[..., None]
        img = np.clip(base + noise, 0, 255).astype(np.uint8)
        backgrounds.append(img)
        blueness.append(128 - cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 2].mean())
    blueness = np.array(blueness)

    def spearman(a, b):
        ra, rb = stats.rankdata(a), stats.rankdata(b)
        return float(np.corrcoef(ra, rb)[0, 1])

    rows, curves = [], {}
    for bird, d in data.items():
        lo = _logodds(model, [paste_bird(d["image"], d["mask"], bg) for bg in backgrounds], device)
        rho = spearman(blueness, lo)
        perm = np.array([spearman(rng.permutation(blueness), lo) for _ in range(n_perm)])
        p_value = (np.sum(np.abs(perm) >= abs(rho)) + 1) / (n_perm + 1)
        order = np.argsort(blueness)
        k = n // 3
        rows.append({"bird": short(bird), "bird_type": d["label"], "n_backgrounds": n,
                     "spearman_rho": round(rho, 3), "permutation_p": float(f"{p_value:.4f}"),
                     "share_waterbird_least_blue_third": round(float((lo[order[:k]] > 0).mean()), 2),
                     "share_waterbird_most_blue_third": round(float((lo[order[-k:]] > 0).mean()), 2)})
        curves[bird] = lo
    save_csv(rows, "task2_expE_synthetic_backgrounds.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 2.2]})
    strip = np.concatenate([backgrounds[i][:, :IMG_SIZE // 4] for i in np.argsort(blueness)[::6]], axis=1)
    axes[0].imshow(strip)
    axes[0].axis("off")
    axes[0].set_title("Sample of the random backgrounds\n(sorted from least to most blue)", fontsize=10)
    for bird, lo in curves.items():
        p = 1 / (1 + np.exp(-lo))
        axes[1].scatter(blueness, p, s=14, alpha=0.7,
                        label=f"{short(bird)} (rho={next(r['spearman_rho'] for r in rows if r['bird'] == short(bird)):.2f})")
    axes[1].axhline(0.5, color="gray", linestyle=":", linewidth=1)
    axes[1].set_xlabel("Background blueness (-b* in LAB)")
    axes[1].set_ylabel("P(waterbird)")
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].legend(fontsize=8, loc="center left")
    axes[1].set_title(f"Experiment E - {n} independent random backgrounds")
    fig.tight_layout()
    save_figure(fig, "task2_expE_synthetic_backgrounds.png")

    print(f"\n[Task 2] Experiment E - {n} random backgrounds: blueness vs. P(waterbird)")
    print(f"  {'Bird':20s} {'rho':>6s} {'perm. p':>8s} {'waterbird share: least blue':>28s} {'most blue':>10s}")
    for r in rows:
        print(f"  {r['bird']:20s} {r['spearman_rho']:6.2f} {r['permutation_p']:8.4f} "
              f"{r['share_waterbird_least_blue_third']:28.0%} {r['share_waterbird_most_blue_third']:10.0%}")
    return rows


def task2_preprocessing_check(model, device) -> list[dict]:
    """
    Robustness check: the checkpoint stores only the normalisation, not the
    resize/crop used in training. The customer images are therefore also
    evaluated with the additional evaluation transform
    (resize 256 + center crop 224) and with a horizontal flip, to verify that
    the findings do not depend on the preprocessing choice.
    """
    variants = {
        "resize 224 (used)": transforms.Resize((IMG_SIZE, IMG_SIZE)),
        "resize 256 + crop 224": transforms.Compose(
            [transforms.Resize((256, 256)), transforms.CenterCrop(IMG_SIZE)]),
        "resize 224 + h-flip": transforms.Compose(
            [transforms.Resize((IMG_SIZE, IMG_SIZE)),
             transforms.RandomHorizontalFlip(p=1.0)]),
    }
    rows = []
    for name in IMAGES:
        original = Image.open(IMAGE_DIR / name).convert("RGB")
        row = {"image": short(name)}
        for label, transform in variants.items():
            pred, probs = predict(model, transform(original), device)
            row[label] = f"{pred} ({probs[1]:.2f})"
        rows.append(row)
    save_csv(rows, "task2_preprocessing_check.csv")

    print("\n[Task 2] Robustness check - prediction (P waterbird) per preprocessing")
    print(f"  {'Image':20s} " + " ".join(f"{v:>24s}" for v in variants))
    for r in rows:
        print(f"  {r['image']:20s} " + " ".join(f"{r[v]:>24s}" for v in variants))
    return rows


# =============================================================================
# Task 3 - Summary for the diagnosis
# =============================================================================
def task3_summary(preds, cams, isolation, anova, dose, occlusion,
                  shift, colour, synthetic, blank_controls) -> None:
    """Write the key evidence used for the final diagnosis to a text file."""
    n = len(preds)
    acc = sum(r["predicted"] == r["true"] for r in preds)
    follows_bg = sum(r["predicted"] == BG_TO_CLASS[r["background"]] for r in preds)
    bg_only = [r for r in isolation if r["condition"] == "background only"]
    bg_only_ok = sum(r["predicted"] == BG_TO_CLASS[r["background"]] for r in bg_only)
    bird_eta = next(a for a in anova if a["factor"] == "bird")
    bg_eta = next(a for a in anova if a["factor"] == "background")

    lines = [
        "Assignment 1 - Model Forensics: key evidence",
        f"Customer images: correct {acc}/{n}, prediction = background type {follows_bg}/{n}",
        "Grad-CAM ratio (energy on bird / bird area): "
        + ", ".join(f"{c['image']} {c['ratio']}" for c in cams),
        f"Bird-removed inputs (reflection may remain): classified by background type {bg_only_ok}/{len(bg_only)}",
        "Blank controls (no bird or scene): "
        + ", ".join(f"{r['control']} -> {r['predicted']} (P(landbird)={r['p_landbird']:.6f})"
                    for r in blank_controls),
        "Landbird findings come from one bird (Cape May Warbler); only two water backgrounds.",
        "Background occupies approximately 86-91% of each image; attribution shares must be area-normalised.",
        f"ANOVA eta^2: bird {bird_eta['eta_squared']:.1%} (p={bird_eta['p_value']}), "
        f"background {bg_eta['eta_squared']:.1%} (p={bg_eta['p_value']})",
        "Dose-response switch points: "
        + ", ".join(f"{d['bird']} {d['switch_point']}" for d in dose),
        "Occlusion ratio (evidence on bird / bird area): "
        + ", ".join(f"{o['image']} {o['ratio']}" for o in occlusion),
    ]
    lines.append(
        "Evaluation shift (from swap composites): expected accuracy "
        + ", ".join(f"{int(r['typical_share'] * 100)}% typical -> "
                    f"{r['expected_accuracy']:.1%}" for r in shift["curve_points"]))
    lines.append(
        "Colour vs. texture (mean P(waterbird), all birds): "
        + ", ".join(f"{c['texture']} texture/{c['colour']} colour {c['mean_p_waterbird_all']}"
                    for c in colour))
    lines.append(
        "Random backgrounds (blueness vs. log-odds): "
        + ", ".join(f"{r['bird']} rho={r['spearman_rho']} (p={r['permutation_p']})"
                    for r in synthetic))
    lines += [
        "",
        "Diagnosis: the model relies partly on a spurious background "
        "correlation: water scenes can increase waterbird scores. A landbird "
        "output alone does not demonstrate recognition of land. Scene structure "
        "contributes beyond a simple colour cue in the tested inputs. Bird features "
        "dominate for typical birds; for less typical birds the background "
        "can override them.",
    ]
    (TASK3_DIR / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n[Task 3] " + "\n         ".join(lines))


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Waterbirds model forensics")
    parser.add_argument("--show", action="store_true",
                        help="open the figures after the analysis")

    args = parser.parse_args()

    for folder in (TASK1_DIR, RESULTS_DIR, TASK3_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(CHECKPOINT, device)

    # Prepare image, bird mask and bird-free background once for all analyses
    data = {}
    for name, info in IMAGES.items():
        image = load_image(name)
        mask = get_bird_mask(name, device)
        data[name] = {"image": image, "mask": mask,
                      "background": remove_bird(image, mask),
                      "label": info["label"], "bg_type": info["background"]}

    preds = task1_predictions(model, device, data)
    cams = task2_gradcam(model, device, data)
    blank_controls = task2_blank_controls(model, device)
    isolation = task2_isolation(model, device, data)
    swap_rows, anova = task2_background_swap(model, device, data)
    dose = task2_dose_response(model, device, data)
    occlusion = task2_occlusion(model, device, data)
    task2_preprocessing_check(model, device)
    shift = task2_evaluation_shift(swap_rows, preds)
    colour = task2_colour_texture(model, device, data)
    synthetic = task2_synthetic_backgrounds(model, device, data)
    task3_summary(preds, cams, isolation, anova, dose, occlusion, shift,
                  colour, synthetic, blank_controls)

    print(f"\nOutputs saved in: {TASK1_DIR}, {RESULTS_DIR} and {TASK3_DIR}")
    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
