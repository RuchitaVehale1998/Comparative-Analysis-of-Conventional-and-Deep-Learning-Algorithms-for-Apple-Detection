"""
Apple detection inference using a trained YOLOv8 model.

Runs the trained detector over one image or a folder of images, saves the
annotated output(s), and writes per-detection results (bounding boxes +
confidence) to a CSV file.

Example
-------
    python detect.py --weights ../models/best.pt \
                     --source ./images \
                     --out ./outputs

The model is single-class ("apple", class id 0), so every detected box is an
apple. The ``--class-id`` flag is kept for completeness if a multi-class model
is ever substituted.
"""

import argparse
import csv
import os
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 apple detection inference")
    parser.add_argument("--weights", default="../models/best.pt",
                        help="Path to the trained .pt weights file")
    parser.add_argument("--source", required=True,
                        help="Path to an image file or a directory of images")
    parser.add_argument("--out", default="outputs",
                        help="Directory to write annotated images and the CSV")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold")
    parser.add_argument("--class-id", type=int, default=0,
                        help="Class id to count (0 = apple for the single-class model)")
    parser.add_argument("--show", action="store_true",
                        help="Display each annotated image in a window")
    return parser.parse_args()


def main():
    args = parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    results = model(args.source, conf=args.conf)

    apple_count = 0
    detection_data = []

    for result in results:
        # name the annotated image after its source file when available
        stem = Path(result.path).stem if getattr(result, "path", None) else "frame"
        for box in result.boxes:
            cls = int(box.cls)
            # Genuine class filter (the original scripts compared cls to itself,
            # which was always True). For the single-class model class id 0 = apple.
            if cls != args.class_id:
                continue
            apple_count += 1
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = float(box.conf[0])
            detection_data.append([cls,
                                   f"{x1:.4f}", f"{y1:.4f}",
                                   f"{x2:.4f}", f"{y2:.4f}",
                                   f"{confidence:.2f}"])

        annotated = result.plot()
        out_img = out_dir / f"{stem}_detected.jpg"
        cv2.imwrite(str(out_img), annotated)
        if args.show:
            cv2.imshow("Apple Detection", annotated)
            cv2.waitKey(0)

    if args.show:
        cv2.destroyAllWindows()

    csv_path = out_dir / "detection_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Class ID", "X1", "Y1", "X2", "Y2", "Confidence"])
        writer.writerows(detection_data)
        writer.writerow(["Apple Count", apple_count])

    print(f"Total apples detected: {apple_count}")
    print(f"Annotated images and CSV saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
