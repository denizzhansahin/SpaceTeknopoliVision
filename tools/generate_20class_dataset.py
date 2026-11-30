#!/usr/bin/env python3
"""
SpaceTeknopoliVision (STV) - 20-Class Daily Life Dataset Generator.
Generates a complete dataset with 20 daily-life classes conforming to STV normalized dual format.
"""

import argparse
import os
import random
import sys
from pathlib import Path
import numpy as np
import yaml

DAILY_LIFE_20_CLASSES = [
    "insan",
    "araba",
    "kedi",
    "kopek",
    "elma",
    "armut",
    "agac",
    "ev",
    "telefon",
    "bilgisayar",
    "bisiklet",
    "motosiklet",
    "otobus",
    "masa",
    "sandalye",
    "bardak",
    "sise",
    "kitap",
    "canta",
    "kapi",
]


def write_ppm(filepath: Path, width: int, height: int, pixels: np.ndarray):
    """Write an RGB numpy array to binary Netpbm PPM (P6) format."""
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    with open(filepath, "wb") as f:
        f.write(header)
        f.write(pixels.tobytes())


def generate_dataset(
    output_dir: Path,
    num_train: int = 20,
    num_val: int = 6,
    num_test: int = 4,
    imgsz: int = 128,
    neg_ratio: float = 0.10,
):
    output_dir = output_dir.resolve()
    print(f"[Dataset Generator] Generating 20-class dataset at: {output_dir}")
    print(f" -> Classes ({len(DAILY_LIFE_20_CLASSES)}): {', '.join(DAILY_LIFE_20_CLASSES)}")
    print(f" -> Negative background ratio: {neg_ratio * 100:.1f}% (0-byte empty labels)")

    splits = {
        "train": num_train,
        "val": num_val,
        "test": num_test,
    }

    total_negatives = 0

    for split, count in splits.items():
        img_dir = output_dir / "images" / split
        lbl_dir = output_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            img_name = f"{split}_{idx:04d}"
            ppm_path = img_dir / f"{img_name}.ppm"
            lbl_path = lbl_dir / f"{img_name}.txt"

            # Check if this sample is a negative background sample
            is_negative = (random.random() < neg_ratio)

            # Create synthetic background color/texture
            bg_color = np.array([
                random.randint(40, 100),
                random.randint(40, 100),
                random.randint(40, 100),
            ], dtype=np.uint8)
            img = np.full((imgsz, imgsz, 3), bg_color, dtype=np.uint8)

            label_lines = []

            if not is_negative:
                num_objects = random.randint(1, 3)
                for _ in range(num_objects):
                    class_id = random.randint(0, len(DAILY_LIFE_20_CLASSES) - 1)
                    bw = random.uniform(0.15, 0.40)
                    bh = random.uniform(0.15, 0.40)
                    xc = random.uniform(bw / 2.0 + 0.05, 1.0 - bw / 2.0 - 0.05)
                    yc = random.uniform(bh / 2.0 + 0.05, 1.0 - bh / 2.0 - 0.05)

                    # Draw patch into image
                    x1 = int(max(0, (xc - bw / 2.0) * imgsz))
                    y1 = int(max(0, (yc - bh / 2.0) * imgsz))
                    x2 = int(min(imgsz - 1, (xc + bw / 2.0) * imgsz))
                    y2 = int(min(imgsz - 1, (yc + bh / 2.0) * imgsz))

                    patch_color = np.array([
                        random.randint(120, 255),
                        random.randint(120, 255),
                        random.randint(120, 255),
                    ], dtype=np.uint8)
                    img[y1:y2, x1:x2] = patch_color

                    # Alternating between bounding box and polygon
                    if random.random() > 0.5:
                        # Polygon mode: 4 corner points
                        px1, py1 = x1 / imgsz, y1 / imgsz
                        px2, py2 = x2 / imgsz, y1 / imgsz
                        px3, py3 = x2 / imgsz, y2 / imgsz
                        px4, py4 = x1 / imgsz, y2 / imgsz
                        line = f"{class_id} {px1:.5f} {py1:.5f} {px2:.5f} {py2:.5f} {px3:.5f} {py3:.5f} {px4:.5f} {py4:.5f}"
                    else:
                        # Bounding box mode: class xc yc w h
                        line = f"{class_id} {xc:.5f} {yc:.5f} {bw:.5f} {bh:.5f}"

                    label_lines.append(line)
            else:
                total_negatives += 1

            # Save PPM image
            write_ppm(ppm_path, imgsz, imgsz, img)

            # Save label file (Empty 0-byte file if negative)
            with open(lbl_path, "w", encoding="utf-8") as f:
                f.write("\n".join(label_lines) + ("\n" if label_lines else ""))

    # Create data.yaml
    data_yaml_dict = {
        "path": str(output_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(DAILY_LIFE_20_CLASSES)},
        "nc": len(DAILY_LIFE_20_CLASSES),
    }

    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_yaml_dict, f, default_flow_style=False, sort_keys=False)

    print(f"[Dataset Generator] Successfully generated {splits} split samples!")
    print(f"[Dataset Generator] Config written to: {yaml_path}")
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic 20-class daily life dataset")
    parser.add_argument("--output", type=str, default="datasets/custom_20class", help="Target dataset directory")
    parser.add_argument("--num-train", type=int, default=20, help="Number of training images")
    parser.add_argument("--num-val", type=int, default=6, help="Number of validation images")
    parser.add_argument("--num-test", type=int, default=4, help="Number of test images")
    parser.add_argument("--imgsz", type=int, default=128, help="Synthetic image resolution (square)")
    parser.add_argument("--neg-ratio", type=float, default=0.10, help="Fraction of empty 0-byte negative background samples")
    args = parser.parse_args()

    out_p = Path(args.output)
    generate_dataset(out_p, args.num_train, args.num_val, args.num_test, args.imgsz, args.neg_ratio)


if __name__ == "__main__":
    main()
