"""
SpaceTeknopoliVision - stv_net Command-Line Interface.
Supports autonomous frame extraction, hard-negative mining, and model training.
"""

import sys
import argparse
from pathlib import Path
from typing import Optional

# Ensure repository root in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stv_net.data.negative_miner import HardNegativeVideoMiner


def build_parser():
    parser = argparse.ArgumentParser(
        prog="stv_net",
        description="SpaceTeknopoliVision (stv_net) CLI - Data, Mining, and Core Neural Tools",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # 1. EXTRACT-FRAMES / MINE-NEGATIVES
    extract_parser = subparsers.add_parser(
        "extract-frames",
        help="Extract high-entropy unique frames and mine hard-negative background samples from videos"
    )
    extract_parser.add_argument("--video-dir", "--video_dir", dest="video_dir", type=str, required=True, help="Directory containing raw video files or path to single video")
    extract_parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, required=True, help="Output dataset directory")
    extract_parser.add_argument("--fps", type=float, default=1.0, help="Extraction frame rate target (default: 1.0 fps)")
    extract_parser.add_argument("--mine-negatives", "--mine_negatives", dest="mine_negatives", action="store_true", default=True, help="Mine hard-negatives with 0-byte label files (default: True)")
    extract_parser.add_argument("--min-entropy", "--min_entropy", dest="min_entropy", type=float, default=4.2, help="Minimum Shannon information entropy threshold in bits (default: 4.2)")
    extract_parser.add_argument("--min-laplacian", "--min_laplacian", dest="min_laplacian", type=float, default=45.0, help="Minimum discrete Laplacian variance threshold for sharpness (default: 45.0)")
    extract_parser.add_argument("--hash-threshold", "--hash_threshold", dest="hash_threshold", type=int, default=6, help="pHash Hamming distance threshold for duplicate frame rejection (default: 6)")
    extract_parser.add_argument("--max-frames-per-video", type=int, default=None, help="Maximum qualified frames to extract per video")

    return parser


def run_extract_frames(args):
    miner = HardNegativeVideoMiner(
        hash_threshold=args.hash_threshold,
        min_laplacian_var=args.min_laplacian,
        min_shannon_entropy=args.min_entropy,
    )

    out_base = Path(args.output_dir)
    img_dir = str(out_base / "images")
    lbl_dir = str(out_base / "labels") if args.mine_negatives else None

    v_path = Path(args.video_dir)
    if v_path.is_file():
        video_files = [v_path]
    elif v_path.is_dir():
        exts = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
        video_files = [p for p in sorted(v_path.iterdir()) if p.suffix.lower() in exts]
    else:
        raise FileNotFoundError(f"Video input path not found: {args.video_dir}")

    print(f"[STV Negative Miner] Found {len(video_files)} video source(s) to process.")
    print(f"[STV Negative Miner] Shannon Entropy >= {args.min_entropy} | Laplacian Var >= {args.min_laplacian} | Hash Thresh = {args.hash_threshold}")

    total_saved = 0
    total_skipped = 0

    for idx, vf in enumerate(video_files, 1):
        print(f"[{idx}/{len(video_files)}] Processing: {vf.name}...")
        res = miner.extract_from_video(
            video_path=str(vf),
            output_img_dir=img_dir,
            output_lbl_dir=lbl_dir,
            fps=args.fps,
            mine_negatives=args.mine_negatives,
            max_frames=args.max_frames_per_video,
        )
        total_saved += res["saved"]
        total_skipped += res["skipped"]
        print(f"   -> Saved: {res['saved']} frames | Skipped: {res['skipped']} (Rejections: {res['rejections']})")

    print("\n" + "=" * 60)
    print(f"[STV Negative Miner Complete] Total Saved: {total_saved} | Total Filtered: {total_skipped}")
    print(f"Images output directory: {img_dir}")
    if lbl_dir:
        print(f"0-Byte Labels directory: {lbl_dir}")
    print("=" * 60)


def main():
    parser = build_parser()
    # Check if first arg is a known subcommand
    if len(sys.argv) > 1 and sys.argv[1] == "extract-frames":
        args = parser.parse_args()
        run_extract_frames(args)
    else:
        # Delegate other commands (train, predict, export, info, stream) to spaceteknopolivision.cli
        from spaceteknopolivision.cli import main as stv_cli_main
        stv_cli_main()


if __name__ == "__main__":
    main()
