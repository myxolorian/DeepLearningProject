"""
CAUCAFall Dataset Preprocessing for RT-DETR / YOLO (Ultralytics format).

What this script does:
1. Reads raw CAUCAFall frames (.png) and bounding-box labels (.txt) without
   modifying any raw files.
2. Fixes 3 known label filename typos and skips 3 broken/unlabeled images.
3. Splits by subject (6 train / 2 val / 2 test) stratified across lighting
   (natural, artificial, 0 lux night vision) and occlusion.
4. Subsamples train with stride=2 (every 2nd frame) and keeps val & test at
   stride=1 (100% of frames).
5. Proportionally resizes 720x480 -> 640x427 (keeping normalized YOLO boxes
   exact) and saves high-quality .jpg files.
6. Writes data.yaml, split_manifest.csv, and CAUCAFALL_640_PREPROCESSED.zip for DLI.
"""

import csv
import re
import shutil
import zipfile
from pathlib import Path
from PIL import Image

# --- Paths ---
RAW_DIR = Path(r"D:\TugasKuliahKevinm\Tugas Kuliah Kevin\Semester 5\DL\Dataset CAUCAFall\Dataset CAUCAFall\CAUCAFall")
PROJECT_DIR = Path(r"D:\TugasKuliahKevinm\Tugas Kuliah Kevin\Semester 5\DL\DeepLearningProject")
OUT_DIR = PROJECT_DIR / "Dataset" / "CAUCAFALL_640_PREPROCESSED"
ZIP_PATH = PROJECT_DIR / "Dataset" / "CAUCAFALL_640_PREPROCESSED.zip"

# --- Stratified Subject-Disjoint Split (6 Train / 2 Val / 2 Test) ---
SPLITS = {
    "train": ["Subject.1", "Subject.2", "Subject.5", "Subject.6", "Subject.7", "Subject.9"],
    "val":   ["Subject.4", "Subject.10"],
    "test":  ["Subject.3", "Subject.8"],
}

STRIDE_BY_SPLIT = {
    "train": 2,  # every 2nd frame (10 fps) to reduce redundancy & speed up DLI training
    "val":   1,  # keep 100% of frames for exact validation
    "test":  1,  # keep 100% of frames for exact testing
}

# --- Image Settings ---
TARGET_WIDTH = 640   # 720x480 -> 640x427 (exact 3:2 aspect ratio)
JPEG_QUALITY = 95

# --- Verified Raw Dataset Anomalies ---
TYPO_LABEL_FIXES = {
    ("Subject.8", "Hop", "sals800096.png"): "sals800096a.txt",
    ("Subject.8", "Pick up object", "res800090.png"): "res800090a.txt",
    ("Subject.9", "Walk", "cams900140.png"): "cams900140w.txt",
}

SKIP_IMAGES = {
    ("Subject.2", "Fall backwards", "cas200091 - copia.png"),  # duplicate of cas200092.png
    ("Subject.5", "Kneel", "ars500236.png"),                   # missing .txt label
    ("Subject.6", "Walk", "cams600260.png"),                   # missing .txt label
}


def frame_sort_key(img_path: Path) -> tuple[int, str]:
    """Sort frames numerically by the trailing digits in the filename."""
    match = re.search(r"(\d+)$", img_path.stem)
    return (int(match.group(1)) if match else -1, img_path.name)


def collect_pairs(subject: str, activity_dir: Path) -> list[tuple[Path, Path, int]]:
    """Return time-ordered (png_path, txt_path, class_id) pairs for one activity."""
    pairs = []
    activity = activity_dir.name
    png_files = sorted(activity_dir.glob("*.png"), key=frame_sort_key)

    for png_path in png_files:
        key = (subject, activity, png_path.name)
        if key in SKIP_IMAGES:
            continue

        if key in TYPO_LABEL_FIXES:
            txt_path = activity_dir / TYPO_LABEL_FIXES[key]
        else:
            txt_path = activity_dir / f"{png_path.stem}.txt"

        if not txt_path.exists():
            raise FileNotFoundError(f"Unexpected missing label for {png_path}")

        line = txt_path.read_text(encoding="utf-8").strip().splitlines()[0]
        class_id = int(line.split()[0])
        pairs.append((png_path, txt_path, class_id))

    return pairs


def resize_and_save_jpg(src_png: Path, dst_jpg: Path) -> None:
    """Proportionally resize image to TARGET_WIDTH and save as high-quality JPEG."""
    with Image.open(src_png) as img:
        w, h = img.size
        target_height = round(h * (TARGET_WIDTH / w))
        resized = img.convert("RGB").resize((TARGET_WIDTH, target_height), Image.Resampling.LANCZOS)
        resized.save(dst_jpg, format="JPEG", quality=JPEG_QUALITY)


def write_data_yaml(out_dir: Path) -> None:
    """Write Ultralytics data.yaml with relative paths for portability to NVIDIA DLI."""
    content = (
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: nofall\n"
        "  1: fall\n"
    )
    (out_dir / "data.yaml").write_text(content, encoding="utf-8")


def create_dli_zip(out_dir: Path, zip_path: Path) -> None:
    """Package processed dataset into a single zip ready to upload to NVIDIA DLI."""
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w") as zf:
        for file_path in sorted(out_dir.rglob("*")):
            if file_path.is_file():
                # JPEGs are already compressed; store them directly for fast zipping
                compress = zipfile.ZIP_STORED if file_path.suffix == ".jpg" else zipfile.ZIP_DEFLATED
                zf.write(file_path, arcname=file_path.relative_to(out_dir), compress_type=compress)


def main() -> None:
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw CAUCAFall folder not found: {RAW_DIR}")

    # Start clean so reruns never leave stale files behind
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    for split in SPLITS:
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    stats = {split: {0: 0, 1: 0} for split in SPLITS}

    for split, subjects in SPLITS.items():
        stride = STRIDE_BY_SPLIT[split]
        print(f"Processing {split} (stride={stride}, subjects={subjects})...")

        for subject in subjects:
            subject_dir = RAW_DIR / subject
            for activity_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
                pairs = collect_pairs(subject, activity_dir)
                kept_pairs = pairs[::stride]

                safe_subj = subject.replace(".", "")
                safe_act = activity_dir.name.replace(" ", "_")

                for png_path, txt_path, class_id in kept_pairs:
                    new_stem = f"{safe_subj}_{safe_act}_{png_path.stem}"
                    dst_jpg = OUT_DIR / "images" / split / f"{new_stem}.jpg"
                    dst_txt = OUT_DIR / "labels" / split / f"{new_stem}.txt"

                    resize_and_save_jpg(png_path, dst_jpg)
                    shutil.copy2(txt_path, dst_txt)

                    stats[split][class_id] += 1
                    manifest_rows.append({
                        "split": split,
                        "subject": subject,
                        "activity": activity_dir.name,
                        "filename": f"{new_stem}.jpg",
                        "class_id": class_id,
                        "class_name": "fall" if class_id == 1 else "nofall",
                    })

    # Write manifest & data.yaml
    manifest_path = OUT_DIR / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "subject", "activity", "filename", "class_id", "class_name"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    write_data_yaml(OUT_DIR)

    print("Creating zip archive for NVIDIA DLI...")
    create_dli_zip(OUT_DIR, ZIP_PATH)

    # Print summary
    print("\n=== Preprocessing Summary ===")
    total_all = 0
    for split in ("train", "val", "test"):
        n0, n1 = stats[split][0], stats[split][1]
        total = n0 + n1
        total_all += total
        pct_fall = (100.0 * n1 / total) if total else 0.0
        print(f"  {split:5s}: {total:5d} images | nofall (0): {n0:5d} | fall (1): {n1:4d} ({pct_fall:.1f}%)")
    zip_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"  TOTAL: {total_all:5d} images")
    print(f"  Output folder: {OUT_DIR}")
    print(f"  DLI zip file : {ZIP_PATH} ({zip_mb:.1f} MB)")


if __name__ == "__main__":
    main()
