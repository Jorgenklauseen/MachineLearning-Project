"""
The figures used in the report, made from the trained models and the saved results.

Examples:
    python -m src.experiments.report_figures                        # all five figures
    python -m src.experiments.report_figures --figures errors       # only one
"""
import argparse
import csv
from collections import Counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.data import COMPARISON_DIR, RESULTS_DIR
from src.experiments.common_evaluation import load_model, test_split
from src.experiments.gradcam_share import SEEDS, TRIMAP_BACKGROUND, mask_transform
from src.tools.make_background_test import PET_DIR, load, make_bg_only, make_pet_only
from src.train.train_cnn import MEAN, STD, eval_transform

OUT_DIR = RESULTS_DIR / "report_figures"
FIGURES = ["variants", "curves", "errors", "accuracy", "gradcam"]
DPI = 300

VARIANT_IMAGE = "Abyssinian_201"   
CURVE_SEEDS = (0, 1, 2)            
ERROR_PAIRS = 2                    
ERROR_IMAGES = 2                   
ERROR_SEED = 0                    
GRADCAM_IMAGES = 3                 
GRADCAM_SEED = 0                   

MODEL_LABELS = [("svm_hog", "HOG\nSVM"), ("svm_hog_color", "HOG + colour\nSVM"), ("pet_cnn", "PetCNN"),
                ("pet_cnn_v2", "PetCNN v2"), ("resnet50", "ResNet-50\n(pretrained)")]
CNN_LABELS = [("pet_cnn", "PetCNN"), ("pet_cnn_v2", "PetCNN v2"), ("resnet50", "ResNet-50")]

VARIANT_STYLE = [("original", "Original", "#257de0"), ("pet_only", "Animal only", "#f47230"),
                 ("bg_only", "Background only", "#00b894")]
TEXT, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"


def model_view(name):
    x = eval_transform(Image.open(PET_DIR / "images" / f"{name}.jpg").convert("RGB"))
    return np.clip(x.permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN), 0, 1)


def figure_variants(path):
    image, trimap = load(VARIANT_IMAGE)
    panels = [(image, "(a) Original"), (make_pet_only(image, trimap), "(b) Animal only"),
              (make_bg_only(image, trimap, "box"), "(c) Background only")]
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.15))
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def figure_curves(path):
    style = {"font.size": 8, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED}
    lines = [("train", "Training", "#257de0", (0, (4, 2))), ("val", "Validation", "#f47230", "-")]
    rows = [("accuracy", "Accuracy (%)", 100), ("loss", "Loss", 1)]
    top = [0.0] * len(rows)   # highest value in each row, so the shared y-axis shows every band
    with plt.rc_context(style):
        fig, axes = plt.subplots(len(rows), len(CNN_LABELS), figsize=(7.0, 4.0), sharey="row")
        for col, (model, label) in enumerate(CNN_LABELS):
            runs = []
            for seed in CURVE_SEEDS:
                with open(RESULTS_DIR / model / "training" / f"{model}_seed{seed}.csv", newline="",
                          encoding="utf-8") as f:
                    runs.append(list(csv.DictReader(f)))
            epochs = np.arange(1, len(runs[0]) + 1)
            for row, (metric, ylabel, scale) in enumerate(rows):
                ax = axes[row, col]
                for prefix, name, color, dash in lines:
                    values = scale * np.array([[float(r[f"{prefix}_{metric}"]) for r in run] for run in runs])
                    ax.fill_between(epochs, values.min(axis=0), values.max(axis=0), color=color, alpha=0.2,
                                    linewidth=0)
                    ax.plot(epochs, values.mean(axis=0), color=color, linestyle=dash, linewidth=1.5, label=name)
                    top[row] = max(top[row], values.max())
                ax.set_xlim(1, epochs[-1])
                ax.yaxis.grid(True, color=GRID, linewidth=0.6)
                ax.set_axisbelow(True)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                if col == 0:
                    ax.set_ylabel(ylabel, color=TEXT)
            axes[0, col].set_title(label, fontsize=8.5, color=TEXT)
            axes[-1, col].set_xlabel("Epoch", color=TEXT)
        axes[0, 0].set_ylim(0, 100)
        axes[1, 0].set_ylim(0, 1.05 * top[1])
        axes[0, 0].legend(loc="upper left", frameon=False, fontsize=7.5, handlelength=2.2)
        fig.tight_layout(pad=0.3, w_pad=1.0, h_pad=0.8)
        fig.savefig(path, dpi=DPI)
        plt.close(fig)


def figure_errors(path):
    run = f"resnet50_seed{SEEDS['resnet50']}"
    with open(COMPARISON_DIR / "experiment2_predictions.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == run]
    confusions = Counter((r["true"], r["pred_original"]) for r in rows if r["pred_original"] != r["true"])
    rng = np.random.default_rng(ERROR_SEED)

    fig, axes = plt.subplots(ERROR_PAIRS, ERROR_IMAGES + 1, figsize=(7.0, 2.6 * ERROR_PAIRS), squeeze=False)
    for row, ((true, pred), count) in enumerate(confusions.most_common(ERROR_PAIRS)):
        print(f"  {true} predicted as {pred}: {count} images")
        wrong = sorted(r["name"] for r in rows if r["true"] == true and r["pred_original"] == pred)
        right = sorted(r["name"] for r in rows if r["true"] == pred and r["pred_original"] == pred)
        picks = list(rng.choice(wrong, ERROR_IMAGES, replace=False)) + [rng.choice(right)]
        titles = [f"True: {true}\nPredicted: {pred}"] * ERROR_IMAGES + [f"Correctly classified\n{pred}"]
        for ax, name, title in zip(axes[row], picks, titles):
            ax.imshow(model_view(name))
            ax.set_title(title, fontsize=7.5, pad=3)
            ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.01, wspace=0.05, hspace=0.25)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def figure_accuracy(path):
    acc = {}
    with open(COMPARISON_DIR / "experiment2_summary.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["seed"] in ("", "mean"):
                acc[(r["model"], r["variant"])] = 100 * float(r["accuracy"])

    style = {"font.size": 8, "axes.edgecolor": MUTED, "xtick.color": TEXT, "ytick.color": MUTED}
    with plt.rc_context(style):
        draw_accuracy(acc, path)


def draw_accuracy(acc, path):
    fig, ax = plt.subplots(figsize=(6.3, 2.55))
    x = np.arange(len(MODEL_LABELS))
    width = 0.27
    for i, (variant, label, color) in enumerate(VARIANT_STYLE):
        values = [acc[(model, variant)] for model, _ in MODEL_LABELS]
        bars = ax.bar(x + (i - 1) * width, values, width=width, color=color, edgecolor="white", linewidth=1.0,
                      label=label, zorder=3)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.2, f"{value:.1f}", ha="center", va="bottom",
                    fontsize=6.5, color=TEXT, zorder=4)
    ax.axhline(100 / 37, color=MUTED, linestyle=(0, (4, 3)), linewidth=0.8, zorder=2, label="Chance (2.7 %)")
    ax.set_xticks(x, [label for _, label in MODEL_LABELS])
    ax.set_ylabel("Test accuracy (%)", color=TEXT)
    ax.set_ylim(0, 104)
    ax.set_xlim(-0.55, len(MODEL_LABELS) - 0.45)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7.5,
              handlelength=1.2, columnspacing=1.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def figure_gradcam(path):
    breeds = test_split()[2]
    with open(COMPARISON_DIR / "gradcam_share_per_image.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    first = f"resnet50_seed{SEEDS['resnet50']}"
    names = [r["name"] for r in rows if r["model"] == first]   
    true = {r["name"]: breeds.index(r["true"]) for r in rows if r["model"] == first}
    saved = {(r["model"], r["name"]): float(r["share"]) for r in rows}
    pick = [names[i] for i in np.random.default_rng(GRADCAM_SEED).choice(len(names), GRADCAM_IMAGES, replace=False)]

    images, masks, pictures = [], [], []
    for name in pick:
        x = eval_transform(Image.open(PET_DIR / "images" / f"{name}.jpg").convert("RGB"))
        trimap = np.asarray(mask_transform(Image.open(PET_DIR / "annotations" / "trimaps" / f"{name}.png")))
        images.append(x)
        masks.append((trimap != TRIMAP_BACKGROUND).astype(np.float32))
        pictures.append(np.clip(x.permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN), 0, 1))

    results = {}
    for model_name, label in CNN_LABELS:
        model = load_model(model_name, SEEDS[model_name])
        layer = model.layer4[-1] if model_name.startswith("resnet50") else model.features[-1]
        with GradCAM(model=model, target_layers=[layer]) as cam:
            heat = cam(input_tensor=torch.stack(images), targets=None)   
            pred = cam.outputs.argmax(dim=1).cpu().numpy()
        shares = (heat * np.array(masks)).sum(axis=(1, 2)) / np.maximum(heat.sum(axis=(1, 2)), 1e-12)
        results[model_name] = (heat, pred, shares)
        for name, share in zip(pick, shares):
            print(f"  {label:<10} {name:<28} share {share:.3f} (saved: "
                  f"{saved.get((f'{model_name}_seed{SEEDS[model_name]}', name), float('nan')):.3f})")

    fig, axes = plt.subplots(len(pick), 1 + len(CNN_LABELS), figsize=(7.0, 1.95 * len(pick)), squeeze=False)
    for row, name in enumerate(pick):
        outline, _ = cv2.findContours((masks[row] * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        axes[row, 0].imshow(pictures[row])
        axes[row, 0].set_title(f"True breed:\n{breeds[true[name]]}", fontsize=7.5, pad=2)
        for col, (model_name, _) in enumerate(CNN_LABELS, start=1):
            heat, pred, shares = results[model_name]
            ax = axes[row, col]
            ax.imshow(show_cam_on_image(pictures[row].astype(np.float32), heat[row], use_rgb=True, image_weight=0.55))
            for contour in outline:
                ax.plot(contour[:, 0, 0], contour[:, 0, 1], color="white", linewidth=0.7)
            correct = pred[row] == true[name]
            ax.set_title(f"{breeds[pred[row]]}{'' if correct else ' (wrong)'}\n$S$ = {shares[row]:.2f}",
                         fontsize=7.5, pad=2, color="black" if correct else "#b2182b")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for col, title in enumerate(["Original"] + [label for _, label in CNN_LABELS]):
        axes[0, col].annotate(title, xy=(0.5, 1.30), xycoords="axes fraction", ha="center", fontsize=8.5,
                              fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.89, bottom=0.01, wspace=0.04, hspace=0.36)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figures", nargs="+", choices=FIGURES, default=FIGURES)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    makers = {"variants": (figure_variants, "variants_example.png"),
              "curves": (figure_curves, "learning_curves.png"),
              "errors": (figure_errors, "error_examples.png"),
              "accuracy": (figure_accuracy, "exp2_accuracy.png"),
              "gradcam": (figure_gradcam, "gradcam_examples.png")}
    for figure in args.figures:
        make, filename = makers[figure]
        print(f"{figure}:")
        make(OUT_DIR / filename)
        print(f"  saved {OUT_DIR / filename}")


if __name__ == "__main__":
    main()