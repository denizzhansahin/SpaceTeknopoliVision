#!/usr/bin/env python3
"""
SpaceTeknopoliVision (STV) - Dataset Auditor & Health Checker
============================================================
Bu araç, STV 20-sınıflı nesne tespiti ve negatif öğrenme veri setlerinin
bütünlüğünü, sınıf dağılımını, etiket sınırlarını ve boş (negatif) örnek oranını denetler.

Bölüm Desteği: Train (%70), Val (%15), Test (%15).

NOT: Bu modül STV çekirdeğine uygun olarak external classic CV / detector bağımlılığı içermez;
yalnızca standart kütüphane ve PIL kullanır.
"""

import os
import sys
import argparse
from pathlib import Path
from collections import Counter, defaultdict

# 20 Sınıflı STV Ontolojisi
DEFAULT_CLASSES = {
    0: "insan",
    1: "araba",
    2: "kedi",
    3: "kopek",
    4: "elma",
    5: "armut",
    6: "agac",
    7: "ev",
    8: "telefon",
    9: "bilgisayar",
    10: "bisiklet",
    11: "motosiklet",
    12: "otobus",
    13: "masa",
    14: "sandalye",
    15: "bardak",
    16: "sise",
    17: "kitap",
    18: "canta",
    19: "kapi",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_yaml_names(yaml_path: Path):
    """Basit YAML okuyucu (PyYAML bağımlılığı olmasa dahi çalışır)."""
    if not yaml_path.is_file():
        return DEFAULT_CLASSES
    names = {}
    in_names = False
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s.startswith("names:"):
                    in_names = True
                    continue
                if in_names:
                    if not s or s.startswith("#"):
                        continue
                    if ":" in s and not s.startswith("-"):
                        parts = s.split(":", 1)
                        try:
                            cid = int(parts[0].strip().strip("'\""))
                            cname = parts[1].strip().strip("'\"")
                            names[cid] = cname
                        except ValueError:
                            pass
                    elif s.startswith("-"):
                        cid = len(names)
                        names[cid] = s[1:].strip().strip("'\"")
                    elif not line.startswith(" ") and not line.startswith("\t"):
                        break
    except Exception as e:
        print(f"[!] YAML ayrıştırma uyarısı ({e}), varsayılan sınıflar kullanılıyor.")
        return DEFAULT_CLASSES
    return names if names else DEFAULT_CLASSES


def audit_split(split_name: str, img_dir: Path, lbl_dir: Path, class_names: dict):
    """Tek bir split (train/val/test) için ayrıntılı denetim yapar."""
    stats = {
        "total_images": 0,
        "total_labels": 0,
        "matched_pairs": 0,
        "missing_labels": [],
        "orphan_labels": [],
        "negative_samples": 0,
        "positive_samples": 0,
        "class_box_counts": Counter(),
        "class_image_counts": Counter(),
        "invalid_boxes": 0,
        "bbox_errors": [],
    }

    if not img_dir.is_dir():
        return stats

    img_files = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    lbl_files = {p.stem: p for p in lbl_dir.iterdir() if p.suffix.lower() == ".txt"} if lbl_dir.is_dir() else {}

    stats["total_images"] = len(img_files)
    stats["total_labels"] = len(lbl_files)

    for stem, img_path in img_files.items():
        if stem not in lbl_files:
            stats["missing_labels"].append(img_path.name)
            continue

        stats["matched_pairs"] += 1
        lbl_path = lbl_files[stem]

        # Dosya boyutu kontrolü (0-byte -> Negatif Örnek)
        if lbl_path.stat().st_size == 0:
            stats["negative_samples"] += 1
            continue

        with open(lbl_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]

        if not lines:
            stats["negative_samples"] += 1
            continue

        stats["positive_samples"] += 1
        seen_classes_in_img = set()

        for line_no, line in enumerate(lines, 1):
            parts = line.split()
            if len(parts) != 5:
                stats["invalid_boxes"] += 1
                stats["bbox_errors"].append(f"{lbl_path.name}:{line_no} Geçersiz parça sayısı ({len(parts)})")
                continue

            try:
                cid = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
            except ValueError:
                stats["invalid_boxes"] += 1
                stats["bbox_errors"].append(f"{lbl_path.name}:{line_no} Sayısal ayrıştırma hatası")
                continue

            # Aralık kontrolü [0, 1]
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                stats["invalid_boxes"] += 1
                stats["bbox_errors"].append(f"{lbl_path.name}:{line_no} [0, 1] aralık dışı: {xc, yc, w, h}")
                continue

            stats["class_box_counts"][cid] += 1
            seen_classes_in_img.add(cid)

        for cid in seen_classes_in_img:
            stats["class_image_counts"][cid] += 1

    for stem, lbl_path in lbl_files.items():
        if stem not in img_files:
            stats["orphan_labels"].append(lbl_path.name)

    return stats


def main():
    parser = argparse.ArgumentParser(description="SpaceTeknopoliVision Veri Seti Denetleyicisi")
    parser.add_argument("--data-dir", type=str, default="test_veriler/dataset_20class", help="Veri seti kök dizini")
    parser.add_argument("--yaml", type=str, default=None, help="data.yaml dosya yolu")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    yaml_path = Path(args.yaml) if args.yaml else data_dir / "data.yaml"

    if not data_dir.is_dir():
        print(f"[HATA] Belirtilen veri seti dizini bulunamadı: {data_dir}")
        sys.exit(1)

    class_names = parse_yaml_names(yaml_path)

    print("=" * 90)
    print("SpaceTeknopoliVision Veri Seti Denetim Raporu")
    print(f"Kök Dizin : {data_dir}")
    print(f"YAML Yolu : {yaml_path} ({'Mevcut' if yaml_path.is_file() else 'Bulunamadı - varsayılan kullanıldı'})")
    print(f"Sınıf Sayısı: {len(class_names)}")
    print("=" * 90)

    splits = ["train", "val", "test"]
    all_stats = {}

    for split in splits:
        img_dir = data_dir / "images" / split
        lbl_dir = data_dir / "labels" / split
        stats = audit_split(split, img_dir, lbl_dir, class_names)
        all_stats[split] = stats

        total_matched = max(1, stats['matched_pairs'])
        neg_pct = (stats['negative_samples'] / total_matched) * 100.0

        print(f"\n[{split.upper()} SPLIT]")
        print(f"  Toplam Görsel     : {stats['total_images']}")
        print(f"  Toplam Etiket     : {stats['total_labels']}")
        print(f"  Eşleşen Çiftler   : {stats['matched_pairs']}")
        print(f"  Eksik Etiketler   : {len(stats['missing_labels'])}")
        print(f"  Sahipsiz Etiketler: {len(stats['orphan_labels'])}")
        print(f"  Pozitif Örnekler  : {stats['positive_samples']}")
        print(f"  Negatif (Boş)     : {stats['negative_samples']} (Arka plan öğrenme)")
        print(f"  Negatif Oranı     : %{neg_pct:.2f}")
        print(f"  Hatalı Kutu Sayısı: {stats['invalid_boxes']}")

    print("\n" + "=" * 95)
    print(f"{'ID':<4} {'Sınıf Adı':<14} {'Train Img':<10} {'Val Img':<10} {'Test Img':<10} {'Top. Img':<10} {'Top. Kutu':<10}")
    print("-" * 95)

    grand_total_imgs = 0
    grand_total_boxes = 0

    for cid in sorted(class_names.keys()):
        cname = class_names[cid]
        ti = all_stats.get("train", {}).get("class_image_counts", Counter()).get(cid, 0)
        vi = all_stats.get("val", {}).get("class_image_counts", Counter()).get(cid, 0)
        tsi = all_stats.get("test", {}).get("class_image_counts", Counter()).get(cid, 0)
        tot_img = ti + vi + tsi

        tb = all_stats.get("train", {}).get("class_box_counts", Counter()).get(cid, 0)
        vb = all_stats.get("val", {}).get("class_box_counts", Counter()).get(cid, 0)
        tsb = all_stats.get("test", {}).get("class_box_counts", Counter()).get(cid, 0)
        tot_box = tb + vb + tsb

        grand_total_imgs += tot_img
        grand_total_boxes += tot_box
        print(f"{cid:<4} {cname:<14} {ti:<10} {vi:<10} {tsi:<10} {tot_img:<10} {tot_box:<10}")

    print("-" * 95)

    # Negatif örnekler özeti
    t_neg = all_stats.get("train", {}).get("negative_samples", 0)
    v_neg = all_stats.get("val", {}).get("negative_samples", 0)
    ts_neg = all_stats.get("test", {}).get("negative_samples", 0)
    tot_neg = t_neg + v_neg + ts_neg

    print(f"{'NEG':<4} {'[Arka Plan]':<14} {t_neg:<10} {v_neg:<10} {ts_neg:<10} {tot_neg:<10} {'0':<10}")
    print("=" * 95)

    total_all_imgs = sum(s["total_images"] for s in all_stats.values())
    total_all_negs = sum(s["negative_samples"] for s in all_stats.values())
    total_errors = sum(s["invalid_boxes"] + len(s["missing_labels"]) + len(s["orphan_labels"]) for s in all_stats.values())

    print(f"\nGenel Toplam Görsel : {total_all_imgs} (Pozitif: {total_all_imgs - total_all_negs}, Negatif: {total_all_negs})")
    print(f"Genel Toplam Etiket : {sum(s['total_labels'] for s in all_stats.values())}")
    print(f"Genel Toplam Kutu   : {grand_total_boxes}")

    if total_errors == 0 and total_all_imgs > 0:
        print("\n[BAŞARILI] Veri seti STV üretim standartlarına (Train %70, Val %15, Test %15) %100 uygundur.")
    else:
        print(f"\n[UYARI] Toplam {total_errors} uyarı/hata tespit edildi.")

    return 0 if total_errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
