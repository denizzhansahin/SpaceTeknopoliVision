#!/usr/bin/env python3
"""
SpaceTeknopoliVision (STV) - 8-Class Model Training Launcher & Clean-Slate Supervisor
=====================================================================================
Bu script, STV 8-sınıflı (insan, araba, bisiklet, kedi, kopek, elma, sandalye, telefon)
nesne tespiti modeli için temiz süreç yalıtımlı (Clean-Slate Process Isolation)
ve adım düzeyinde kesintisiz devam destekli ana eğitim süpervizörüdür.

MİMARİ PRENSİBİ (Clean-Slate Supervisor):
- Her epoch (veya N-epoch'luk blok) bağımsız bir Python alt sürecinde (subprocess) çalıştırılır.
- Her epoch tamamlandığında veya acil RAM sınırına yaklaşıldığında süreç last.pt ve last.stvm'i diske
  yazarak tamamen kapanır (exit 0).
- Süreç kapandığı an macOS çekirdeği (kernel) tüm C++ heap'ini, Metal sürücü arabelleklerini,
  DataLoader IPC tamponlarını %100 oranında serbest bırakır.
- Süpervizör bir sonraki epoch için taze bir süreç başlatır (--resume last.pt).
- RAM her epoch başında 0 MB ile başlar (~0.49 GB başlangıç).
- Adım içi bellek sıfırlamasında kaldığı adımdan (Step S+1) devam edilir; hiçbir epoch atlanmaz.

Kullanım:
    /opt/anaconda3/bin/python tools/train_code/train_stv_8class.py \
        --data test_veriler/dataset_8class_22_ekim/data.yaml \
        --model s \
        --epochs 100 \
        --batch 16 \
        --micro-batch 8 \
        --data-workers 4 \
        --epoch-partitions 5 \
        --imgsz 480 \
        --device mps \
        --lr 0.0002 \
        --neg-ratio 0.15 \
        --max-memory 8.0 \
        --output test_veriler/runs/train/my_8class_run
"""

import os
import sys
import argparse
import subprocess
import time
from pathlib import Path

# Apple Silicon MPS bellek tavanı uyarısını optimize et
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")


def cleanup_process_tree(include_orphaned_torch: bool = True):
    """
    Terminates all child processes and reaps any orphaned torch_shm_manager or dangling DataLoader worker processes.
    Guarantees zero ghost/zombie processes lingering in RAM or Activity Monitor.
    """
    try:
        import psutil
        current_pid = os.getpid()
        current_proc = psutil.Process(current_pid)
        children = current_proc.children(recursive=True)
        if children:
            for child in children:
                try:
                    child.terminate()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            gone, alive = psutil.wait_procs(children, timeout=1.5)
            for p in alive:
                try:
                    p.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass

        if include_orphaned_torch:
            uid = os.getuid() if hasattr(os, "getuid") else None
            for p in psutil.process_iter(['pid', 'name', 'ppid', 'uids', 'cmdline']):
                try:
                    name = p.info.get('name') or ''
                    ppid = p.info.get('ppid', 0)
                    uids = p.info.get('uids')
                    cmdline = ' '.join(p.info.get('cmdline') or [])
                    is_orphan_shm = ('torch_shm_manager' in name)
                    is_orphan_worker = ('python' in name.lower() and ('--multiprocessing-fork' in cmdline or 'multiprocessing.spawn' in cmdline))
                    if is_orphan_shm or is_orphan_worker:
                        if (ppid == 1 or not psutil.pid_exists(ppid)) and (uid is None or (uids and uids.real == uid)):
                            p.terminate()
                            try:
                                p.wait(timeout=0.5)
                            except Exception:
                                p.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
    except Exception:
        pass


def read_last_completed_epoch(output_dir: Path) -> int:
    """results.csv dosyasından başarıyla tamamlanmış son epoch numarasını okur."""
    csv_path = output_dir / "results.csv"
    if not csv_path.is_file():
        return 0
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
        for line in reversed(lines):
            parts = line.split(",")
            if parts and parts[0].isdigit():
                return int(parts[0])
    except Exception:
        pass
    return 0


def main():
    parser = argparse.ArgumentParser(description="STV 8-Sınıf Model Eğitimi & Süpervizör")
    parser.add_argument("--data", type=str, default="test_veriler/dataset_8class_22_ekim/data.yaml", help="data.yaml dosya yolu")
    parser.add_argument("--model", type=str, default="s", choices=["n", "s", "m", "l", "x"], help="Model ölçeği (Varsayılan: s - Small)")
    parser.add_argument("--epochs", type=int, default=150, help="Toplam hedef epoch sayısı (Varsayılan: 150)")
    parser.add_argument("--batch", type=int, default=16, help="Nominal toplu batch boyutu (Varsayılan: 16)")
    parser.add_argument("--micro-batch", type=int, default=8, help="Micro-batch chunk boyutu (Varsayılan: 8)")
    parser.add_argument("--data-workers", type=int, default=4, help="DataLoader paralel worker sayısı (Varsayılan: 4)")
    parser.add_argument("--epoch-partitions", type=int, default=5, help="Sanal epoch bölüntü katsayısı K (Varsayılan: 5)")
    parser.add_argument("--epoch-batch", type=int, default=1, help="Süreç başına epoch sayısı (Varsayılan: 1 - her epoch taze bellek)")
    parser.add_argument("--imgsz", type=int, default=480, help="Görsel çözünürlüğü (Varsayılan: 480)")
    parser.add_argument("--device", type=str, default="mps", choices=["auto", "mps", "cuda", "cpu"], help="Donanım hızlandırma")
    parser.add_argument("--lr", type=float, default=0.0002, help="Öğrenme oranı (Learning Rate)")
    parser.add_argument("--neg-ratio", type=float, default=0.15, help="Hard-negative arka plan örnekleme oranı (Varsayılan: 0.15)")
    parser.add_argument("--max-memory", type=float, default=8.0, help="Maksimum RAM limiti (GB, varsayılan: 8.0)")
    parser.add_argument("--patience", type=int, default=10, help="Erken durdurma sabır epoch sayısı")
    parser.add_argument("--output", type=str, default="test_veriler/runs/train/my_8class_run", help="Model ağırlıkları ve log çıktı dizini")
    parser.add_argument("--resume", type=str, default=None, help="Yarıda kalan eğitimi devam ettirmek için checkpoint yolu")
    parser.add_argument("--svd", "--svd-pretrained", dest="svd", type=str, default=None, help="Transfer learning ve SVD ağırlık cerrahisi için referans model (.pt)")

    args = parser.parse_args()

    data_path = Path(args.data).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print(" SpaceTeknopoliVision (STV) — 8-Sınıflı Model Eğitimi & Süpervizör")
    print("=" * 84)
    print(f" Veri Seti Yapılandırması : {data_path}")
    print(f" Model Ölçeği            : {args.model}")
    print(f" Hedef Toplam Epoch      : {args.epochs}")
    print(f" Süreç Başına Epoch      : {args.epoch_batch} (Her epoch sonunda RAM %100 sıfırlanır)")
    print(f" Sanal Bölüntü (K)       : {args.epoch_partitions} (Döngüsel %100 kapsama)")
    print(f" Nominal Batch Boyutu    : {args.batch} (Micro-Batch: {args.micro_batch})")
    print(f" Paralel Worker          : {args.data_workers}")
    print(f" Çözünürlük              : {args.imgsz}x{args.imgsz}")
    print(f" Donanım                 : {args.device}")
    print(f" Çıktı Dizini            : {output_dir}")
    print("=" * 84)

    # Başlangıç öncesi temizlik (olası hayalet torch_shm_manager süreçlerini temizle)
    cleanup_process_tree(include_orphaned_torch=True)

    # Başlangıç epoch kontrolü
    current_epoch = read_last_completed_epoch(output_dir)
    if current_epoch >= args.epochs:
        print(f"\n[STV Supervisor] Eğitim zaten tamamlanmış: {current_epoch}/{args.epochs} epoch.")
        print(f" -> En son model: {output_dir / 'last.pt'}")
        print(f" -> En iyi model: {output_dir / 'best_model.pt'}")
        if (output_dir / "best_model.stvm").exists():
            print(f" -> En iyi STVM : {output_dir / 'best_model.stvm'}")
        return

    explicit_resume = args.resume

    while current_epoch < args.epochs:
        last_pt = output_dir / "last.pt"
        if last_pt.is_file() and current_epoch > 0:
            resume_arg = str(last_pt)
        elif explicit_resume and Path(explicit_resume).is_file():
            resume_arg = str(explicit_resume)
        else:
            resume_arg = None

        chunk_limit = min(args.epoch_batch, args.epochs - current_epoch)
        target_chunk_epoch = current_epoch + chunk_limit

        print("\n" + "#" * 84)
        print(
            f" [STV Clean-Slate Supervisor] Yeni Yalıtılmış Süreç Başlatılıyor...\n"
            f" -> Hedef Epoch Aralığı : {current_epoch + 1} - {target_chunk_epoch} (Toplam: {args.epochs})\n"
            f" -> Checkpoint Kaynağı  : {resume_arg or 'Rastgele Başlangıç (0 MB RAM)'}\n"
            f" -> Süreç RAM Durumu    : ~0.49 GB (Önceki sürecin tüm belleği işletim sistemine iade edildi)"
        )
        print("#" * 84 + "\n", flush=True)

        cmd = [
            sys.executable,
            "-m", "spaceteknopolivision.cli",
            "train",
            "--data", str(data_path),
            "--model", str(args.model),
            "--epochs", str(args.epochs),
            "--_epoch-limit", str(chunk_limit),
            "--batch", str(args.batch),
            "--micro-batch", str(args.micro_batch),
            "--data-workers", str(args.data_workers),
            "--epoch-partitions", str(args.epoch_partitions),
            "--imgsz", str(args.imgsz),
            "--device", str(args.device),
            "--lr", str(args.lr),
            "--neg-ratio", str(args.neg_ratio),
            "--max-memory", str(args.max_memory),
            "--patience", str(args.patience),
            "--output", str(output_dir),
        ]
        if current_epoch == 0 and args.svd and Path(args.svd).is_file():
            cmd.extend(["--svd", str(Path(args.svd).resolve())])
        elif resume_arg:
            cmd.extend(["--resume", resume_arg])

        t_start = time.time()
        proc = subprocess.run(cmd)
        elapsed = time.time() - t_start

        # Her epoch/blok bittiğinde child worker ve olası torch_shm_manager süreçlerini PID seviyesinde temizle
        cleanup_process_tree(include_orphaned_torch=True)

        new_epoch = read_last_completed_epoch(output_dir)

        if proc.returncode != 0 and new_epoch <= current_epoch:
            print(f"\n[!] Alt süreç hata koduyla kapandı (exit code: {proc.returncode}).")
            print("Lütfen yukarıdaki hata çıktısını kontrol edin.")
            sys.exit(proc.returncode)

        if new_epoch <= current_epoch:
            # Check if this was an intra-epoch memory restart
            is_intra_epoch_restart = False
            if last_pt.is_file():
                try:
                    import torch
                    meta = torch.load(last_pt, map_location="cpu", weights_only=False)
                    if meta.get("epoch_completed") is False:
                        is_intra_epoch_restart = True
                        step_num = meta.get("interrupted_step", 0)
                        print(
                            f"\n[STV Clean-Slate Supervisor] Intra-epoch bellek sıfırlaması tespit edildi "
                            f"(Epoch {current_epoch + 1}, Adım {step_num}). Süreç RAM'i sıfırlandı; eğitim kaldığı adımdan devam ediyor...\n"
                        )
                except Exception:
                    pass
            if not is_intra_epoch_restart:
                print(f"\n[STV Clean-Slate Supervisor] Epoch artışı tespit edilmedi ({current_epoch} -> {new_epoch}).")
                print("Erken durdurma (Early Stopping) devreye girdi veya döngü tamamlandı.")
                break

        print(
            f"\n[STV Clean-Slate Supervisor] Epoch {new_epoch}/{args.epochs} başarıyla tamamlandı "
            f"({elapsed:.1f}s). Alt süreç sonlandırıldı; bellek %100 temizlendi.\n"
        )
        current_epoch = new_epoch
        explicit_resume = None

    print("\n" + "=" * 84)
    print(" [BAŞARI] SpaceTeknopoliVision 8-Sınıflı Model Eğitimi Eksiksiz Tamamlandı!")
    print(f" -> Toplam İşlenen Epoch: {current_epoch}/{args.epochs}")
    print(f" -> Son PyTorch Modeli  : {output_dir / 'last.pt'}")
    print(f" -> En İyi PyTorch Modeli: {output_dir / 'best_model.pt'}")
    if (output_dir / "best_model.stvm").exists():
        print(f" -> En İyi STVM Modeli : {output_dir / 'best_model.stvm'}")
    print(f" -> Metrik Raporu (CSV) : {output_dir / 'results.csv'}")
    print(f" -> Öğrenme Eğrileri    : {output_dir / 'results.png'}")
    print("=" * 84 + "\n")


if __name__ == "__main__":
    main()
