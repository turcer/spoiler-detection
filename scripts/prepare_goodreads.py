"""Download Goodreads plot texts and features or use an unpacked local copy."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = "matmatmat3/goodreads-plot-enrichment"
FILES = json.loads((ROOT / "scripts" / "goodreads_files.json").read_text(encoding="utf-8"))


def prepare(source, stage):
    editions = pd.read_parquet(source / "editions.parquet")
    works = pd.read_parquet(source / "features.parquet")
    history = pd.read_parquet(source / "history.parquet")
    if (len(editions) != 2998 or editions.book_id.nunique() != 2998 or
            editions.reviews.sum() != 325174 or len(works) != 1783 or
            set(works.work_id) != set(editions.work_id) or history.book_key.nunique() != 22476):
        raise ValueError("Unexpected enrichment version")
    for field in ("plot_summary", "plot_text"):
        if (editions[field].fillna("").str.strip().eq("").any() or
                editions.groupby("work_id")[field].nunique().max() != 1):
            raise ValueError(f"Missing or inconsistent {field} in the full-text release")
    if source != stage:
        for name in FILES:
            shutil.copyfile(source / name, stage / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--local", type=Path, help="Unpacked HF dataset root with data/ inside")
    group.add_argument("--repo", default=DEFAULT_DATASET, help="Public Hub ID, owner/dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    parser.add_argument("--force", action="store_true", help="Replace existing local inputs")
    args = parser.parse_args()
    if args.local is None and (not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo)):
        parser.error("Provide --repo owner/dataset or --local path/to/dataset")
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = list(FILES)
    if not args.force and any((args.out / f).exists() for f in outputs):
        parser.error("Inputs exist. Use --force to replace them or select another --out directory.")
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        stage = Path(tmp)
        source = args.local / "data" if args.local else stage
        for name, digest in FILES.items():
            path = source / name
            if not args.local:
                url = f"https://huggingface.co/datasets/{args.repo}/resolve/main/data/{name}"
                print("Downloading", name)
                with urlopen(url, timeout=120) as response, path.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"{name}: expected the enrichment release shipped with this project")
        prepare(source, stage)
        for name in outputs:
            (stage / name).replace(args.out / name)
    print("Validated 2,998 editions and 1,783 works. Inputs saved to", args.out)


if __name__ == "__main__":
    main()
