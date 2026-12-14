"""추출된 연기 프레임(02_frames_raw)을 클립 단위 Train/Val YOLO 데이터셋(03_dataset)으로 구성하는 스크립트.
역할: 같은 영상 클립의 프레임이 train/val 양쪽에 섞이는 데이터 누수(Leakage)를 방지하고,
      Ultralytics YOLO 학습용 images/labels 구조와 data.yaml 및 데이터셋 통계를 생성한다.
연동: capture_smoke_dataset.py 출력물(/home/rokey/fire_digger_data/smoke_yolo/02_frames_raw) 입력.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path


DEFAULT_OUT_ROOT = "/home/rokey/fire_digger_data/smoke_yolo"
VAL_CLIPS = {"clip08_val_mixed", "clip10_bg_val"}


def parse_args():
    parser = argparse.ArgumentParser(description="Build clip-split YOLO smoke dataset")
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT, help="데이터셋 상위 경로")
    return parser.parse_args()


def main():
    args = parse_args()
    out_root = Path(args.out_root)
    raw_dir = out_root / "02_frames_raw"
    ds_dir = out_root / "03_dataset"

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"원본 프레임 디렉터리가 없습니다: {raw_dir}")

    clip_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir() and p.name.startswith("clip"))
    if not clip_dirs:
        raise RuntimeError(f"클립 디렉터리가 없습니다: {raw_dir}")

    stats = {
        "train": {"total": 0, "positive": 0, "negative": 0, "clips": {}},
        "val": {"total": 0, "positive": 0, "negative": 0, "clips": {}},
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix=".03_dataset_tmp_", dir=out_root))
    try:
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            (tmp_dir / sub).mkdir(parents=True, exist_ok=True)

        for clip_dir in clip_dirs:
            split = "val" if clip_dir.name in VAL_CLIPS else "train"
            imgs = sorted(clip_dir.glob("*.jpg"))
            clip_pos = 0
            clip_neg = 0

            for img_path in imgs:
                lbl_path = img_path.with_suffix(".txt")
                if not lbl_path.exists():
                    raise FileNotFoundError(f"라벨 파일이 누락되었습니다: {lbl_path}")
                lbl_text = lbl_path.read_text(encoding="utf-8").strip()

                shutil.copy2(img_path, tmp_dir / "images" / split / img_path.name)
                (tmp_dir / "labels" / split / lbl_path.name).write_text(
                    (lbl_text + "\n") if lbl_text else "", encoding="utf-8"
                )

                stats[split]["total"] += 1
                if lbl_text:
                    stats[split]["positive"] += 1
                    clip_pos += 1
                else:
                    stats[split]["negative"] += 1
                    clip_neg += 1

            stats[split]["clips"][clip_dir.name] = {
                "total": len(imgs),
                "positive": clip_pos,
                "negative": clip_neg,
            }

        # data.yaml 생성 (최종 경로 ds_dir 기준)
        data_yaml = (
            f"path: {ds_dir.resolve()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "nc: 1\n"
            "names:\n"
            "  0: smoke\n"
        )
        (tmp_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

        # 통계 JSON 저장
        total_all = stats["train"]["total"] + stats["val"]["total"]
        summary = {
            "total_images": total_all,
            "train": stats["train"],
            "val": stats["val"],
        }
        (tmp_dir / "dataset_stats.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    # 빌드 성공 시에만 관리 대상(images, labels, data.yaml, dataset_stats.json)을 교체
    # (03_dataset/preview_boxes 등 외부 생성물은 보존, 교체 실패 시 기존 데이터셋 복구)
    managed_items = ("images", "labels", "data.yaml", "dataset_stats.json")
    ds_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(tempfile.mkdtemp(prefix=".03_dataset_bak_", dir=out_root))
    moved_to_backup = []
    moved_to_ds = []
    try:
        for item in managed_items:
            dst = ds_dir / item
            if dst.exists():
                dst.rename(backup_dir / item)
                moved_to_backup.append(item)
        for item in managed_items:
            (tmp_dir / item).rename(ds_dir / item)
            moved_to_ds.append(item)
    except Exception:
        for item in moved_to_ds:
            dst = ds_dir / item
            if dst.exists():
                if dst.is_dir():
                    shutil.rmtree(dst, ignore_errors=True)
                else:
                    dst.unlink(missing_ok=True)
        for item in moved_to_backup:
            bak = backup_dir / item
            if bak.exists():
                bak.rename(ds_dir / item)
        shutil.rmtree(backup_dir, ignore_errors=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    else:
        shutil.rmtree(backup_dir, ignore_errors=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"[build_dataset] 완료! 총 {total_all}장")
    print(f"  - train: {stats['train']['total']}장 (smoke={stats['train']['positive']}, bg={stats['train']['negative']})")
    print(f"  - val  : {stats['val']['total']}장 (smoke={stats['val']['positive']}, bg={stats['val']['negative']})")
    print(f"  - data.yaml: {ds_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
