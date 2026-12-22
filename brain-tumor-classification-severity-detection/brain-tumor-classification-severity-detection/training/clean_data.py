"""
Brain Tumor Classification and Severity Detection — Data cleaning script (Kaggle Nickparvar dataset version)
Folder structure: brain-tumor-mri-dataset/{Training,Testing}/{glioma,meningioma,notumor,pituitary}

Run this AFTER unzipping the Kaggle dataset, BEFORE training.
(Copied here from your Colab notebook for reference — the trained model
this app expects is produced by train_densenet.py in this same folder.)
"""

import os
import hashlib
import shutil
import numpy as np
import cv2
from tqdm import tqdm
from collections import defaultdict

TRAIN_DIR = "Training"
TEST_DIR = "Testing"
CATEGORIES = ["glioma", "meningioma", "notumor", "pituitary"]

CLEANED_TRAIN_DIR = "Cleaned/Training"
CLEANED_TEST_DIR = "Cleaned/Testing"

MIN_DIM = 50
BLANK_STD_THRESHOLD = 5.0


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def perceptual_hash(img, hash_size=8):
    small = cv2.resize(img, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    avg = gray.mean()
    bits = (gray > avg).flatten()
    return "".join("1" if b else "0" for b in bits)


def crop_black_border(img, thresh=10):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > thresh
    if not mask.any():
        return img
    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    return img[y0:y1, x0:x1]


def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    merged = cv2.merge((l2, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def clean_split(src_dir, dst_dir):
    stats = defaultdict(lambda: defaultdict(int))
    seen_exact_hashes = set()

    for category in CATEGORIES:
        src_path = os.path.join(src_dir, category)
        dst_path = os.path.join(dst_dir, category)
        os.makedirs(dst_path, exist_ok=True)

        category_phashes = {}

        for fname in tqdm(os.listdir(src_path), desc=f"Cleaning {category}"):
            fpath = os.path.join(src_path, fname)
            stats[category]["total"] += 1

            img = cv2.imread(fpath, cv2.IMREAD_COLOR)
            if img is None:
                stats[category]["corrupt"] += 1
                continue

            h = file_hash(fpath)
            if h in seen_exact_hashes:
                stats[category]["exact_duplicate"] += 1
                continue
            seen_exact_hashes.add(h)

            h_px, w_px = img.shape[:2]
            if h_px < MIN_DIM or w_px < MIN_DIM:
                stats[category]["too_small"] += 1
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if gray.std() < BLANK_STD_THRESHOLD:
                stats[category]["near_blank"] += 1
                continue

            ph = perceptual_hash(img)
            if ph in category_phashes:
                stats[category]["near_duplicate"] += 1
                continue
            category_phashes[ph] = fpath

            img = crop_black_border(img)
            img = apply_clahe(img)

            out_path = os.path.join(dst_path, fname)
            cv2.imwrite(out_path, img)
            stats[category]["kept"] += 1

    return stats


def print_report(name, stats):
    print(f"\n{'=' * 60}\nCleaning report: {name}\n{'=' * 60}")
    total_kept = 0
    total_all = 0
    for category in CATEGORIES:
        s = stats[category]
        total_kept += s["kept"]
        total_all += s["total"]
        print(f"\n{category}:")
        print(f"  Total scanned:    {s['total']}")
        print(f"  Kept:             {s['kept']}")
        print(f"  Corrupt:          {s['corrupt']}")
        print(f"  Exact duplicates: {s['exact_duplicate']}")
        print(f"  Near duplicates:  {s['near_duplicate']}")
        print(f"  Too small:        {s['too_small']}")
        print(f"  Near-blank:       {s['near_blank']}")
    print(f"\nOverall: kept {total_kept}/{total_all} ({100 * total_kept / total_all:.1f}%)")


def main():
    if os.path.exists("Cleaned"):
        shutil.rmtree("Cleaned")

    train_stats = clean_split(TRAIN_DIR, CLEANED_TRAIN_DIR)
    test_stats = clean_split(TEST_DIR, CLEANED_TEST_DIR)

    print_report("Training", train_stats)
    print_report("Testing", test_stats)

    print("\nClass balance after cleaning (Training):")
    for category in CATEGORIES:
        print(f"  {category}: {train_stats[category]['kept']}")

    print("\nCleaned dataset saved to: Cleaned/")
    print("Point TRAIN_DIR / TEST_DIR in the training script at Cleaned/Training and Cleaned/Testing")


main()
