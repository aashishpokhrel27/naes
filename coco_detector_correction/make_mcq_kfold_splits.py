"""
coco_detector_correction/make_mcq_kfold_splits.py

K-fold variant of make_mcq_split.py, for the same reason PeakPatch/SWNT
comparisons deserve scrutiny: the headline MCQ maximin numbers (78.97%
COCO / 87.36% VOC) were selected on a SINGLE fixed ~5-10% val split, and
reported on the single complementary test split. A skeptical reader can
ask whether the maximin hyperparameter choice (and the resulting test
number) would look different on a different val slice -- with only one
split, that question has no answer. K-fold gives one: every image gets
to be val exactly once, across K non-overlapping folds, so the SAME
grid-search-and-report pipeline (mcq_held_out_minimal.py, unmodified)
runs K times and produces K independent (val-selected hyperparameters,
test accuracy) pairs instead of one -- mean +/- std across folds is a
real robustness statement, "one lucky/unlucky split" is not.

Identical image-level stratification to make_mcq_split.py (see that
file's docstring for why: per-image majority-vote category, so no image
that spans question templates ever gets split across val/test). The only
difference: instead of drawing one val_frac-sized sample per category
from a random permutation, this partitions each category's SAME
permutation into K contiguous, near-equal chunks -- fold i's val set is
chunk i, so across all K folds every image is val exactly once and the
folds exactly tile the full dataset (no image left out, none duplicated).

Each fold is written in the exact same JSON schema make_mcq_split.py
already produces (mcq_csv, val_frac_requested, seed, n_questions, n_val,
n_test, val_row_idx) so mcq_held_out_minimal.py's --split-json consumes
it completely unmodified.

Usage:
  python make_mcq_kfold_splits.py --mcq-csv ../retrieval/COCO-MCQ.csv \\
      --k 5 --seed 0 --out-dir ./coco_mcq_kfold_5
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcq-csv", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.mcq_csv)
    n = len(df)
    templates = df["correct_answer_template"].str.strip().str.lower()
    cats = sorted(templates.unique())
    print(f"{n} questions over {df['image_path'].nunique()} unique images")
    print(f"categories: " + ", ".join(f"{c}={int((templates == c).sum())}" for c in cats))

    img_groups = df.groupby("image_path").groups
    images = sorted(img_groups)
    img_cat = {}
    n_mixed_images = 0
    for img in images:
        rows_i = list(img_groups[img])
        cs = templates.values[rows_i]
        if len(set(cs)) > 1:
            n_mixed_images += 1
        vals, counts = np.unique(cs, return_counts=True)
        img_cat[img] = vals[np.argmax(counts)]
    print(f"{n_mixed_images}/{len(images)} images have questions spanning more "
          f"than one template category (assigned by majority vote)")

    rng = np.random.RandomState(args.seed)
    # one fixed permutation per category, sliced into K contiguous folds --
    # NOT K independent re-samples (that would let images repeat across
    # folds or get dropped entirely; np.array_split on one permutation
    # guarantees a clean, non-overlapping, fully-covering partition even
    # when a category's count doesn't divide evenly by K).
    fold_images = [[] for _ in range(args.k)]
    for c in cats:
        idx = [img for img in images if img_cat[img] == c]
        perm = rng.permutation(len(idx))
        chunks = np.array_split(perm, args.k)
        for fi, chunk in enumerate(chunks):
            fold_images[fi].extend(idx[i] for i in chunk)

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"\n{args.k}-fold split (image-level, stratified by majority-vote category):")
    for fi in range(args.k):
        val_images = set(fold_images[fi])
        val_mask = df["image_path"].isin(val_images).values
        n_val = int(val_mask.sum())
        n_test = n - n_val
        out = {
            "mcq_csv": args.mcq_csv,
            "val_frac_requested": 1.0 / args.k,
            "seed": args.seed,
            "n_questions": n,
            "n_val": n_val,
            "n_test": n_test,
            "val_row_idx": [int(i) for i in np.where(val_mask)[0]],
            "kfold": {"k": args.k, "fold": fi},
        }
        out_path = os.path.join(args.out_dir, f"fold{fi}.json")
        with open(out_path, "w") as f:
            json.dump(out, f)
        cat_str = ", ".join(
            f"{c}={int((val_mask & (templates.values == c)).sum())}" for c in cats)
        print(f"  fold {fi}: {len(val_images)} images -> {n_val} val questions "
              f"({n_val/n*100:.2f}%)  [{cat_str}]  -> {out_path}")

    all_val = set()
    for fi in fold_images:
        all_val.update(fi)
    assert len(all_val) == len(images), \
        f"folds do not exactly tile the image set: {len(all_val)} covered vs {len(images)} total"
    print(f"\nVerified: all {len(images)} images appear as val exactly once across "
          f"the {args.k} folds")


if __name__ == "__main__":
    main()
