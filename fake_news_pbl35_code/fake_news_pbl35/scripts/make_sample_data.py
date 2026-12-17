"""
Creates small synthetic Fake.csv and True.csv files so the pipeline can be
tested without downloading the Kaggle dataset. Results from this data are
NOT meaningful; use it only to check that the code runs.

Usage: python scripts/make_sample_data.py --out-dir data --n 300
"""
import argparse
import os
import random

import pandas as pd

FAKE_PHRASES = [
    "shocking secret the media will not report",
    "they do not want you to know this truth",
    "miracle cure doctors are hiding from you",
    "share before it gets deleted insiders reveal",
    "hidden agenda exposed by anonymous sources",
]
REAL_PHRASES = [
    "officials said the policy will take effect next month",
    "according to the report the budget grew by three percent",
    "parliament passed the bill after a long debate",
    "researchers published findings in a peer reviewed journal",
    "the company reported quarterly earnings in line with forecasts",
]
FILLER = ["the", "city", "government", "people", "market", "today", "new", "year", "public", "news"]


def make_article(phrases, rng):
    words = [rng.choice(phrases)] + [rng.choice(FILLER) for _ in range(rng.randint(20, 60))]
    rng.shuffle(words)
    return " ".join(words)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--n", type=int, default=300, help="articles per class")
    args = parser.parse_args()

    rng = random.Random(42)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, phrases, filename in [
        ("fake", FAKE_PHRASES, "Fake.csv"),
        ("real", REAL_PHRASES, "True.csv"),
    ]:
        rows = [
            {
                "title": f"{name.title()} story {i}",
                "text": make_article(phrases, rng),
                "subject": "sample",
                "date": "2026-01-01",
            }
            for i in range(args.n)
        ]
        pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, filename), index=False)
    print(f"Sample data written to {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
