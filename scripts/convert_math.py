"""Convert MATH dataset (qwedsacf/competition_math) to the repo's parquet format.

Usage:
    python scripts/convert_math.py --input data/competition_math/data/*.parquet --output data/math/all.parquet
"""

import argparse
import glob

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


PROMPT_SCHEMA = pa.list_(
    pa.struct([("content", pa.string()), ("role", pa.string())])
)
REWARD_SCHEMA = pa.struct([("ground_truth", pa.string()), ("style", pa.string())])
EXTRA_SCHEMA = pa.struct([("index", pa.string()), ("split", pa.string())])
OUTPUT_SCHEMA = pa.schema([
    ("prompt", PROMPT_SCHEMA),
    ("source", pa.string()),
    ("id", pa.string()),
    ("data_source", pa.string()),
    ("ability", pa.string()),
    ("reward_model", REWARD_SCHEMA),
    ("extra_info", EXTRA_SCHEMA),
])


def convert_row(row, idx):
    """Convert a MATH dataset row to the repo format."""
    problem = row["problem"]
    solution = row["solution"]
    subject = row.get("type", "math")
    return {
        "prompt": [{"content": problem, "role": "user"}],
        "source": "math",
        "id": f"math/{idx}",
        "data_source": "MATH",
        "ability": subject,
        "reward_model": {"ground_truth": solution, "style": "rule"},
        "extra_info": {"index": f"MATH-{idx}", "split": "all"},
    }


def main():
    parser = argparse.ArgumentParser(description="Convert MATH dataset to repo format")
    parser.add_argument("--input", required=True, help="Path to MATH parquet file(s), supports glob")
    parser.add_argument("--output", required=True, help="Output parquet file path")
    args = parser.parse_args()

    input_files = glob.glob(args.input)
    if not input_files:
        print(f"No files found matching: {args.input}")
        return

    print(f"Loading MATH from: {input_files}")
    df = pd.concat([pd.read_parquet(f) for f in input_files], ignore_index=True)
    print(f"Total rows: {len(df)}")

    rows = [convert_row(row, i) for i, row in df.iterrows()]
    table = pa.Table.from_pylist(rows, schema=OUTPUT_SCHEMA)

    import os
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    pq.write_table(table, args.output)
    print(f"Saved {len(rows)} rows -> {args.output}")


if __name__ == "__main__":
    main()
