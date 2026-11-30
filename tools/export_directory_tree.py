#!/usr/bin/env python3
"""
Tüm proje dizin ağacını ve dosyalarını eksiksiz tarayıp metin dosyasına döken yardımcı araç.
Kullanım:
    python tools/export_directory_tree.py
    python tools/export_directory_tree.py --output tum_dizin.txt
"""

import argparse
import os
import sys


def export_tree(root_dir: str, output_path: str, include_git: bool = False) -> None:
    root_dir = os.path.abspath(root_dir)
    total_dirs = 0
    total_files = 0

    ignored_dirs = {"runs", "test_veriler"}
    if not include_git:
        ignored_dirs.add(".git")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# SPACE TEKNOPOLI VISION - TÜM DİZİN VE DOSYA AĞACI\n")
        f.write(f"# Kök Dizin: {root_dir}\n")
        f.write(f"# ==================================================\n\n")

        for current_root, dirs, files in os.walk(root_dir):
            # Hariç tutulacak dizinleri ağaçtan çıkar (os.walk içine girmesin)
            dirs[:] = [d for d in dirs if d not in ignored_dirs]

            dirs.sort()
            files.sort()

            rel_root = os.path.relpath(current_root, root_dir)
            if rel_root == ".":
                f.write("[KÖK DİZİN]\n")
            else:
                total_dirs += 1
                depth = rel_root.count(os.sep)
                indent = "  " * depth
                f.write(f"{indent}[D] {os.path.basename(current_root)}/ ({rel_root})\n")

            for file in files:
                total_files += 1
                depth = 0 if rel_root == "." else rel_root.count(os.sep) + 1
                indent = "  " * depth
                rel_file = os.path.join(rel_root, file) if rel_root != "." else file
                f.write(f"{indent}[F] {file} ({rel_file})\n")

        f.write(f"\n# ==================================================\n")
        f.write(f"# Toplam Dizin: {total_dirs}\n")
        f.write(f"# Toplam Dosya: {total_files}\n")

    print(f"Başarıyla kaydedildi: {output_path}")
    print(f"Toplam Dizin: {total_dirs}, Toplam Dosya: {total_files}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Proje dosya ve dizin ağacını txt dosyasına aktarır.")
    parser.add_argument(
        "--root",
        type=str,
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="Taranacak kök dizin (varsayılan: proje kök dizini)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Çıktı txt dosyasının yolu (varsayılan: kök dizin/tum_dizin.txt)"
    )
    parser.add_argument(
        "--include-git",
        action="store_true",
        help=".git klasörünü de dahil et (varsayılan: hariç)"
    )
    args = parser.parse_args()

    output_file = args.output
    if output_file is None:
        output_file = os.path.join(args.root, "tum_dizin.txt")

    export_tree(args.root, output_file, include_git=args.include_git)


if __name__ == "__main__":
    main()
