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
Task 3  Diagnosis
        6. Summary of the key numbers written to results/summary.txt.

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
RESULTS_DIR = BASE_DIR / "results"
MASK_DIR = RESULTS_DIR / "masks"

IMG_SIZE = 224
GRAY = np.array([124, 116, 104], dtype=np.uint8)   # ImageNet mean colour
ALPHAS = np.linspace(0, 1, 11)                     # water share 0%..100%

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


def save_csv(rows: list[dict], filename: str) -> None:
    with open(RESULTS_DIR / filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, filename: str) -> None:
    fig.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches="tight")


# =============================================================================
# Bird segmentation and image manipulation
# =============================================================================
def get_bird_mask(name: str, device, score_threshold: float = 0.5) -> np.ndarray:
    """
    Binary 224x224 bird mask (True = bird) from a COCO-pretrained Mask R-CNN.
    The segmenter is independent of the model under investigation. Masks are
    cached as PNG files so they are computed once and can be inspected.
    """
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    cache = MASK_DIR / f"{Path(name).stem}_mask.png"
    if cache.exists():
        return np.array(Image.open(cache).convert("L")) > 127

    from torchvision.models.detection import (
        MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2)

    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    bird_id = weights.meta["categories"].index("bird")
    segmenter = maskrcnn_resnet50_fpn_v2(weights=weights).to(device).eval()

    with torch.no_grad():
        out = segmenter([TO_TENSOR(load_image(name)).to(device)])[0]

    is_bird = out["labels"] == bird_id
    keep = is_bird & (out["scores"] >= score_threshold)
    if keep.sum() == 0 and is_bird.any():          # fall back to best bird
        keep = torch.zeros_like(is_bird)
        keep[torch.nonzero(is_bird)[0]] = True
    if keep.sum() == 0:
        raise RuntimeError(f"No bird found in {name}; create the mask manually.")

    mask = (out["masks"][keep, 0] > 0.5).any(dim=0).cpu().numpy()
    Image.fromarray((mask * 255).astype(np.uint8)).save(cache)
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
    save_figure(fig, "task1_predictions.png")
    save_csv(rows, "task1_predictions.csv")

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


# =============================================================================
# Task 3 - Summary for the diagnosis
# =============================================================================
def task3_summary(preds, cams, isolation, anova, dose) -> None:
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
        f"Background only (no bird): classified by background type {bg_only_ok}/{len(bg_only)}",
        f"ANOVA eta^2: bird {bird_eta['eta_squared']:.1%} (p={bird_eta['p_value']}), "
        f"background {bg_eta['eta_squared']:.1%} (p={bg_eta['p_value']})",
        "Dose-response switch points: "
        + ", ".join(f"{d['bird']} {d['switch_point']}" for d in dose),
        "",
        "Diagnosis: the model relies on a spurious background correlation "
        "(water -> waterbird, land -> landbird). For atypical birds the "
        "background decides the prediction.",
    ]
    (RESULTS_DIR / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n[Task 3] " + "\n         ".join(lines))


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Waterbirds model forensics")
    parser.add_argument("--show", action="store_true",
                        help="open the figures after the analysis")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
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
    isolation = task2_isolation(model, device, data)
    _, anova = task2_background_swap(model, device, data)
    dose = task2_dose_response(model, device, data)
    task3_summary(preds, cams, isolation, anova, dose)

    print(f"\nAll figures and tables saved in: {RESULTS_DIR}")
    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()