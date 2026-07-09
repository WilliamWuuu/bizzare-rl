"""Split datasets into train/val sets.

Reads a parquet file and splits it into train.parquet and val.parquet
in the same directory.

Usage:
    # Split MATH with 1.5% validation
    python scripts/split_dataset.py --input data/math/all.parquet --val_ratio 0.015

    # Split AMC23 with 10% validation
    python scripts/split_dataset.py --input data/AMC23/test.parquet --val_ratio 0.1

    # Split AIME24 with 10% validation
    python scripts/split_dataset.py --input data/AIME24/test.parquet --val_ratio 0.1
"""

import argparse
import os
import random

import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description="Split dataset into train/val")
    parser.add_argument("--input", required=True, help="Input parquet file path")
    parser.add_argument("--val_ratio", type=float, default=0.015, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Read input
    table = pq.read_table(args.input)
    df = table.to_pandas()
    print(f"Loaded {len(df)} rows from {args.input}")

    # Shuffle and split
    random.seed(args.seed)
    indices = list(range(len(df)))
    random.shuffle(indices)

    n_val = max(1, int(len(df) * args.val_ratio))
    val_indices = sorted(indices[:n_val])
    train_indices = sorted(indices[n_val:])

    train_df = df.iloc[train_indices]
    val_df = df.iloc[val_indices]

    # Save to same directory as input
    out_dir = os.path.dirname(args.input)
    train_path = os.path.join(out_dir, "train.parquet")
    val_path = os.path.join(out_dir, "val.parquet")

    train_table = table.take(train_indices)
    val_table = table.take(val_indices)

    pq.write_table(train_table, train_path)
    pq.write_table(val_table, val_path)

    print(f"Train: {len(train_df)} rows -> {train_path}")
    print(f"Val:   {len(val_df)} rows -> {val_path}")


if __name__ == "__main__":
    main()
