"""Download the public full-text dataset or use an unpacked local copy."""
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
DEFAULT_DATASET = "matmatmat3/kinopoisk-spoilers"
FILES = json.loads((ROOT / "scripts" / "kinopoisk_files.json").read_text(encoding="utf-8"))


def prepare(source, out):
    def read(name):
        table = pd.read_parquet(source / f"{name}.parquet")
        digest = table.text.map(lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())
        if not digest.eq(table.text_sha256).all():
            raise ValueError(f"Text integrity check failed for {name}")
        return table

    def combine(name, expected):
        frames = []
        for split, counts in expected.items():
            table = read(f"{name}-{split}")
            actual = (table.review_id.nunique(), len(table), int(table.label.sum()))
            if actual != counts or not table.split.eq(split).all() or table.label.isna().any():
                raise ValueError(f"Unexpected {name} {split} statistics: {actual}")
            frames.append(table)
        result = pd.concat(frames, ignore_index=True).sort_values("row_id")
        if result.groupby("review_id").split.nunique().max() != 1:
            raise ValueError("Review shared across splits")
        return result

    manual = combine("manual", {"dev": (16, 218, 11), "test": (48, 652, 31),
                                 "targeted": (20, 445, 49)})
    assisted = combine("assisted", {"train": (3142, 80720, 6627), "valid": (447, 11732, 1013),
                                     "test": (896, 24064, 2018)})
    context = read("context").rename(columns={"original_label": "label"})
    fields = ["film_id", "film", "review_id", "sentence_id", "kind", "text",
              "start", "end", "label", "split_group"]
    all_rows = pd.concat([assisted[fields + ["row_id"]], context[fields + ["row_id"]]])
    all_rows = all_rows.sort_values("row_id")
    if all_rows.row_id.tolist() != list(range(123350)) or manual.row_id.tolist() != list(range(1315)):
        raise ValueError("Unexpected record order or incomplete context")
    manual = manual.rename(columns={"film": "item_id", "text": "sentence"})
    columns = ["sentence_id", "review_id", "item_id", "split", "previous_sentence",
               "sentence", "next_sentence", "label"]
    manual[columns].to_csv(out / "kinopoisk_final.csv", encoding="utf-8-sig",
                           lineterminator="\r\n", index=False)
    all_rows[fields].to_json(out / "Kinopoisk_sentences.jsonl", orient="records",
                             lines=True, force_ascii=False)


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
    outputs = ["kinopoisk_final.csv", "Kinopoisk_sentences.jsonl"]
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
                raise ValueError(f"{name}: expected the full-text release shipped with this project")
        prepare(source, stage)
        for name in outputs:
            (stage / name).replace(args.out / name)
    print("Validated 116,516 assisted and 1,315 manual labels. Inputs saved to", args.out)


if __name__ == "__main__":
    main()
