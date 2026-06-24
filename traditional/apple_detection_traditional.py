"""
Apple detection using traditional image-processing techniques (no training).

Pipeline: HSV colour segmentation -> morphological opening/closing ->
bilateral filtering -> distance transform + watershed -> Canny edges +
contour circle-fitting, with Local Binary Pattern (LBP) texture analysis.

This is a de-Colab'd, runnable version of the final pipeline in
``apple_detection_traditional.ipynb`` (it replaces ``cv2_imshow`` with file
output / matplotlib and takes paths on the command line).

Example
-------
    python apple_detection_traditional.py --source path/to/image_or_dir --out outputs
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


def preprocess_image(image):
    """Convert BGR image to HSV colour space."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def segment_apples(image_hsv):
    """Segment red apple regions in HSV and refine the mask."""
    lower_red1 = np.array([0, 80, 80])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([155, 66, 65])
    upper_red2 = np.array([180, 255, 255])

    mask_hsv1 = cv2.inRange(image_hsv, lower_red1, upper_red1)
    mask_hsv2 = cv2.inRange(image_hsv, lower_red2, upper_red2)
    mask_hsv = cv2.bitwise_or(mask_hsv1, mask_hsv2)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1, 1))
    opened = cv2.morphologyEx(mask_hsv, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    combined_mask = cv2.bilateralFilter(closed, 5, 40, 40)
    return mask_hsv1, mask_hsv2, combined_mask


def apply_watershed(image, mask):
    """Separate touching/overlapping apples via distance transform + watershed."""
    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(binary, kernel, iterations=3)

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.7 * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(image, markers)
    out = image.copy()
    out[markers == -1] = [255, 0, 0]
    return out


def detect_apples(image, mask, min_radius=5, max_radius=50):
    """Detect apples by fitting minimum enclosing circles to contours."""
    edges = cv2.Canny(mask, 80, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected = []
    for contour in contours:
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if min_radius <= radius <= max_radius:
            detected.append((int(x), int(y), int(radius)))
            cv2.circle(image, (int(x), int(y)), int(radius), (0, 255, 0), 2)
    return image, edges, detected


def apply_lbp(image, neighborhood_size=3):
    """Local Binary Pattern texture descriptor over the grayscale image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lbp = np.zeros_like(gray)
    weights = [2 ** i for i in range(neighborhood_size ** 2 - 1)]
    h = neighborhood_size // 2
    for i in range(h, gray.shape[0] - h):
        for j in range(h, gray.shape[1] - h):
            center = gray[i, j]
            binary = (gray[i - 1:i + 2, j - 1:j + 2] >= center).astype(int).flatten()
            binary = np.delete(binary, 4)  # drop the centre pixel
            lbp[i, j] = np.sum(binary * weights)
    return cv2.normalize(lbp, None, 0, 255, cv2.NORM_MINMAX)


def process_image(image_path, out_dir, save_panel=True):
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Skipping unreadable image: {image_path}")
        return 0

    hsv = preprocess_image(image)
    mask1, mask2, combined = segment_apples(hsv)
    lbp = apply_lbp(image)
    watershed = apply_watershed(image.copy(), combined)
    result, edges, detected = detect_apples(image.copy(), combined)

    stem = Path(image_path).stem
    cv2.imwrite(str(Path(out_dir) / f"{stem}_detected.jpg"), result)

    if save_panel:
        titles = ["Original", "HSV Mask 1", "HSV Mask 2", "Final Mask",
                  "LBP", "Canny Edges", "Watershed", "Detected Apples"]
        images = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB), mask1, mask2, combined,
                  lbp, edges, cv2.cvtColor(watershed, cv2.COLOR_BGR2RGB),
                  cv2.cvtColor(result, cv2.COLOR_BGR2RGB)]
        fig, axes = plt.subplots(3, 3, figsize=(15, 9))
        for ax, img, title in zip(axes.ravel(), images, titles):
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
            ax.set_title(title, fontsize=10, weight="bold")
            ax.axis("off")
        for ax in axes.ravel()[len(images):]:
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(str(Path(out_dir) / f"{stem}_panel.png"), dpi=120)
        plt.close(fig)

    print(f"{stem}: detected {len(detected)} apples")
    return len(detected)


def main():
    parser = argparse.ArgumentParser(description="Traditional apple detection pipeline")
    parser.add_argument("--source", required=True, help="Image file or directory")
    parser.add_argument("--out", default="outputs", help="Output directory")
    parser.add_argument("--no-panel", action="store_true",
                        help="Skip saving the intermediate-stages panel figure")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    src = Path(args.source)
    if src.is_dir():
        exts = (".png", ".jpg", ".jpeg")
        paths = sorted(p for p in src.iterdir() if p.suffix.lower() in exts)
    else:
        paths = [src]

    total = sum(process_image(p, out_dir, save_panel=not args.no_panel) for p in paths)
    print(f"Total apples detected across {len(paths)} image(s): {total}")


if __name__ == "__main__":
    main()
