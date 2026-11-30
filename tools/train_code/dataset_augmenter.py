#!/usr/bin/env python3
"""
SpaceTeknopoliVision (STV) - Dataset Augmenter
==============================================
Bu modül, STV nesne tespiti veri setleri için temiz (external classic CV / detector bağımlılığı içermeyen)
çevrimdışı veri zenginleştirme (data augmentation) aracıdır.

Desteklenen Zenginleştirmeler:
1. Geometrik Yatay Çevirme (Horizontal Flip) - BBox X koordinatlarını tersler: x' = 1.0 - x
2. Geometrik Dikey Çevirme (Vertical Flip) - BBox Y koordinatlarını tersler: y' = 1.0 - y
3. Fotometrik Parlaklık (Brightness Enhancement) - PIL ImageEnhance ile
4. Fotometrik Kontrast (Contrast Enhancement) - PIL ImageEnhance ile
5. Fotometrik Renk Doygunluğu (Color Saturation) - PIL ImageEnhance ile
6. Negatif Örnek Desteği: Boş (0-byte) etiketli negatif görseller zenginleştirildiğinde
   etiket dosyaları da 0-byte olarak korunur.
"""

import os
import sys
import argparse
from pathlib import Path

try:
    from PIL import Image, ImageEnhance
except ImportError:
    Image = None
    ImageEnhance = None

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def transform_bbox_lines(lines, flip_h=False, flip_v=False):
    """normalized-box kutu koordinatlarını dönüştürür (class_id xc yc w h)."""
    new_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = parts[0]
        xc, yc, w, h = map(float, parts[1:])

        if flip_h:
            xc = max(0.0, min(1.0, 1.0 - xc))
        if flip_v:
            yc = max(0.0, min(1.0, 1.0 - yc))

        new_lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
    return new_lines


def process_image(img_path: Path, lbl_path: Path, out_img_dir: Path, out_lbl_dir: Path, ops: dict):
    """Tek bir görsel ve etiket dosyasına seçilen zenginleştirmeleri uygular."""
    try:
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            stem = img_path.stem

            # Etiket satırlarını oku
            is_negative = (not lbl_path.is_file()) or (lbl_path.stat().st_size == 0)
            lines = []
            if not is_negative:
                with open(lbl_path, "r", encoding="utf-8") as f:
                    lines = [l for l in f if l.strip()]

            # 1. Yatay Çevirme
            if ops.get("hflip"):
                aug_img = img.transpose(Image.FLIP_LEFT_RIGHT)
                out_img_name = f"{stem}_hflip.jpg"
                out_lbl_name = f"{stem}_hflip.txt"
                aug_img.save(out_img_dir / out_img_name, quality=92)
                out_lbl_p = out_lbl_dir / out_lbl_name
                if is_negative:
                    out_lbl_p.write_text("")
                else:
                    new_lines = transform_bbox_lines(lines, flip_h=True)
                    out_lbl_p.write_text("".join(new_lines))

            # 2. Dikey Çevirme
            if ops.get("vflip"):
                aug_img = img.transpose(Image.FLIP_TOP_BOTTOM)
                out_img_name = f"{stem}_vflip.jpg"
                out_lbl_name = f"{stem}_vflip.txt"
                aug_img.save(out_img_dir / out_img_name, quality=92)
                out_lbl_p = out_lbl_dir / out_lbl_name
                if is_negative:
                    out_lbl_p.write_text("")
                else:
                    new_lines = transform_bbox_lines(lines, flip_v=True)
                    out_lbl_p.write_text("".join(new_lines))

            # 3. Parlaklık Artırma
            if ops.get("brightness"):
                enhancer = ImageEnhance.Brightness(img)
                aug_img = enhancer.enhance(1.25)
                out_img_name = f"{stem}_bright.jpg"
                out_lbl_name = f"{stem}_bright.txt"
                aug_img.save(out_img_dir / out_img_name, quality=92)
                out_lbl_p = out_lbl_dir / out_lbl_name
                if is_negative:
                    out_lbl_p.write_text("")
                else:
                    out_lbl_p.write_text("".join(lines))

            # 4. Kontrast Artırma
            if ops.get("contrast"):
                enhancer = ImageEnhance.Contrast(img)
                aug_img = enhancer.enhance(1.20)
                out_img_name = f"{stem}_contrast.jpg"
                out_lbl_name = f"{stem}_contrast.txt"
                aug_img.save(out_img_dir / out_img_name, quality=92)
                out_lbl_p = out_lbl_dir / out_lbl_name
                if is_negative:
                    out_lbl_p.write_text("")
                else:
                    out_lbl_p.write_text("".join(lines))

            # 5. Renk / Doygunluk Artırma
            if ops.get("color"):
                enhancer = ImageEnhance.Color(img)
                aug_img = enhancer.enhance(1.30)
                out_img_name = f"{stem}_color.jpg"
                out_lbl_name = f"{stem}_color.txt"
                aug_img.save(out_img_dir / out_img_name, quality=92)
                out_lbl_p = out_lbl_dir / out_lbl_name
                if is_negative:
                    out_lbl_p.write_text("")
                else:
                    out_lbl_p.write_text("".join(lines))

        return True
    except Exception as e:
        print(f"[!] Hata: {img_path.name} zenginleştirilemedi: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="SpaceTeknopoliVision Temiz Veri Zenginleştirici")
    parser.add_argument("--img-dir", type=str, required=True, help="Kaynak görsel dizini (Örn: images/train)")
    parser.add_argument("--lbl-dir", type=str, required=True, help="Kaynak etiket dizini (Örn: labels/train)")
    parser.add_argument("--out-img-dir", type=str, default=None, help="Çıktı görsel dizini (Varsayılan: kaynak dizin)")
    parser.add_argument("--out-lbl-dir", type=str, default=None, help="Çıktı etiket dizini (Varsayılan: kaynak dizin)")
    parser.add_argument("--hflip", action="store_true", help="Yatay çevirme uygula")
    parser.add_argument("--vflip", action="store_true", help="Dikey çevirme uygula")
    parser.add_argument("--brightness", action="store_true", help="Parlaklık artırma uygula")
    parser.add_argument("--contrast", action="store_true", help="Kontrast artırma uygula")
    parser.add_argument("--color", action="store_true", help="Renk doygunluğu artırma uygula")
    parser.add_argument("--all", action="store_true", help="Tüm zenginleştirmeleri uygula")

    args = parser.parse_args()

    if Image is None:
        print("[HATA] 'Pillow' (PIL) kütüphanesi bulunamadı.")
        print("Lütfen Pillow yüklü Python ortamını kullanın (Örn: /opt/anaconda3/bin/python) veya 'pip install pillow' çalıştırın.")
        sys.exit(1)

    img_dir = Path(args.img_dir).resolve()
    lbl_dir = Path(args.lbl_dir).resolve()
    out_img_dir = Path(args.out_img_dir).resolve() if args.out_img_dir else img_dir
    out_lbl_dir = Path(args.out_lbl_dir).resolve() if args.out_lbl_dir else lbl_dir

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    ops = {
        "hflip": args.hflip or args.all,
        "vflip": args.vflip or args.all,
        "brightness": args.brightness or args.all,
        "contrast": args.contrast or args.all,
        "color": args.color or args.all,
    }

    if not any(ops.values()):
        print("[!] Hiçbir zenginleştirme seçilmedi (--hflip, --brightness veya --all kullanın).")
        return

    img_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS and not any(tag in p.stem for tag in ["_hflip", "_vflip", "_bright", "_contrast", "_color"])])

    print("=" * 70)
    print("SpaceTeknopoliVision Veri Zenginleştirme Başlatılıyor")
    print(f"Kaynak Görseller: {img_dir} ({len(img_files)} adet orijinal görsel)")
    print(f"Kaynak Etiketler: {lbl_dir}")
    print(f"Çıktı Dizini    : {out_img_dir}")
    print(f"Seçilen İşlemler: {[k for k, v in ops.items() if v]}")
    print("=" * 70)

    success_count = 0
    for idx, img_path in enumerate(img_files, 1):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if process_image(img_path, lbl_path, out_img_dir, out_lbl_dir, ops):
            success_count += 1
        if idx % 500 == 0 or idx == len(img_files):
            print(f" -> İlerleme: {idx}/{len(img_files)} görsel işlendi.")

    print(f"[TAMAMLANDI] Toplam {success_count} görsel başarıyla zenginleştirildi.")


if __name__ == "__main__":
    main()
