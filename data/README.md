# Data access

Keep local inputs in this directory. The public code repository contains saved results and a verification script. It excludes the original review texts and collected book plots.

| Local file | Used by | Origin |
|---|---|---|
| kinopoisk_final.csv | Baseline, III–V | 84 reviews, 1,315 manual sentence labels |
| Kinopoisk_sentences.jsonl | Baseline, II–V | API collection, 4,485 reviews, 116,516 labeled sentences |
| editions.parquet | I–II | 2,998 editions with plot_summary and plot_text |
| features.parquet | Optional | Precomputed lexical features for 1,783 works |
| history.parquet | II | 22,476 eligible outside editions |
| goodreads_reviews_spoiler.json.gz | I–II | Official Goodreads Spoilers release |

## Russian reviews

The full-text dataset includes both Russian corpora, plot summaries and all context records required by the project. The large corpus was collected through a publicly accessible Kinopoisk API. The smaller sample was selected from [blinoff/kinopoisk](https://huggingface.co/datasets/blinoff/kinopoisk). Its final sentence labels were agreed by the authors.

From the project root, run:

~~~sh
python -m pip install -r requirements-baseline.txt
python scripts/prepare_kinopoisk.py --repo matmatmat3/kinopoisk-spoilers
~~~

For offline preparation, pass the unpacked dataset root containing README.md and data/:

~~~sh
python scripts/prepare_kinopoisk.py --local ../huggingface
~~~

Both routes build kinopoisk_final.csv and Kinopoisk_sentences.jsonl. Existing files are protected unless --force is supplied. Use --out to select a different output directory. The loader checks against scripts/kinopoisk_files.json to detect a different release.

The manual CSV contains 1,315 sentences including previous and next sentences. The assisted JSONL has 123,350 rows. Only 116,516 have kind=sentence and a resolved label. The remaining 6,834 rows support context and filtering. The notebook uses the original record order. The included plot summaries match those defined in the notebooks. Internal notes are excluded.

## Goodreads

Obtain the **review subset with parsed spoiler tags** from [UCSD Book Graph](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/UCSD%20Book%20Graph.html) for academic use. Please follow the authors' restriction on redistribution. The notebook reads one of these alternatives, in priority order:

1. revk.zip containing goodreads_reviews_spoiler.json at the archive root
2. goodreads_reviews_spoiler.json.gz
3. goodreads_reviews_spoiler.json

Keep the original line order. The raw unparsed release and the generic book metadata are not substitutes.

Download the [plot enrichment](https://huggingface.co/datasets/matmatmat3/goodreads-plot-enrichment) using one of the following commands. Use the second command for a local dataset directory.

~~~sh
python scripts/prepare_goodreads.py --repo matmatmat3/goodreads-plot-enrichment
python scripts/prepare_goodreads.py --local ../goodreads-plot-enrichment
~~~

The loader checks the release and installs three files. Part I tokenizes plot_text, filters by the review vocabulary and measures overlap with the whole text and its last third. Part II groups editions by work_id and vectorizes plot_summary with the training TF-IDF vocabulary. The history table determines eligible outside editions. The precomputed lexical features are retained as a separate reference. If you have the earlier feature-only version locally, pass --force to prepare_goodreads.py to replace the three local inputs.

Keep both Russian and English files under data/ for the full notebook. For only the Russian transfer experiment use kinopoisk.ipynb. For a dependency-free check run python scripts/verify.py.
