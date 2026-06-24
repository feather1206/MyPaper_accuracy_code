import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score


# =========================
# Config
# =========================
PREDICTED_DIR = r"Your_pred_folder"
GROUND_TRUTH_DIR = r"Your_gt_folder"
FILENAME = "image.png"

THRESHOLD = 255  # binary mask assumption


# =========================
# Utils
# =========================
def load_gray_image(path: str):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return img


def binarize(image: np.ndarray, threshold: int = 255):
    """
    Convert grayscale mask to binary mask.
    Assumes clean 0/255 input by default.
    """
    return (image == threshold).astype(np.uint8)


def compute_metrics(gt: np.ndarray, pred: np.ndarray):
    """
    Compute Precision, Recall, IoU.
    """
    gt_flat = gt.flatten()
    pred_flat = pred.flatten()

    precision = precision_score(gt_flat, pred_flat, zero_division=0)
    recall = recall_score(gt_flat, pred_flat, zero_division=0)

    intersection = np.logical_and(gt, pred).sum()
    union = np.logical_or(gt, pred).sum()
    iou = intersection / union if union > 0 else 0.0

    return precision, recall, iou


def create_overlay(gt: np.ndarray, pred: np.ndarray):
    """
    TP: Green
    FN: Red
    FP: Blue
    """
    h, w = gt.shape
    color_map = np.zeros((h, w, 3), dtype=np.uint8)

    tp = (pred == 1) & (gt == 1)
    fn = (pred == 0) & (gt == 1)
    fp = (pred == 1) & (gt == 0)

    color_map[tp] = [0, 255, 0]
    color_map[fn] = [255, 0, 0]
    color_map[fp] = [0, 0, 255]

    return color_map


def visualize(gt, pred, overlay):
    fig, axes = plt.subplots(1, 4, figsize=(15, 5))

    axes[0].imshow(pred, cmap="gray")
    axes[0].set_title("Prediction")
    axes[0].axis("off")

    axes[1].imshow(gt, cmap="gray")
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    # Legend
    legend = np.zeros((100, 300, 3), dtype=np.uint8)
    legend[10:40, 10:60] = [0, 255, 0]
    legend[10:40, 110:160] = [255, 0, 0]
    legend[10:40, 210:260] = [0, 0, 255]

    axes[3].imshow(legend)
    axes[3].set_title("Legend (TP/FN/FP)")
    axes[3].axis("off")

    plt.tight_layout()
    plt.show()


# =========================
# Main
# =========================
def main():
    pred_path = os.path.join(PREDICTED_DIR, FILENAME)
    gt_path = os.path.join(GROUND_TRUTH_DIR, FILENAME)

    pred_img = load_gray_image(pred_path)
    gt_img = load_gray_image(gt_path)

    # resize pred to GT (mask-safe)
    gt_h, gt_w = gt_img.shape
    pred_img = cv2.resize(pred_img, (gt_w, gt_h), interpolation=cv2.INTER_NEAREST)

    # binarization
    pred_bin = binarize(pred_img, THRESHOLD)
    gt_bin = binarize(gt_img, THRESHOLD)

    # metrics
    precision, recall, iou = compute_metrics(gt_bin, pred_bin)

    print("=== Evaluation Metrics ===")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"IoU:       {iou:.4f}")

    # visualization
    overlay = create_overlay(gt_bin, pred_bin)
    visualize(gt_bin, pred_bin, overlay)


if __name__ == "__main__":
    main()
