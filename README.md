# Sentence-Level Spoiler Detection in Book and Film Reviews

**Matvey Panfilov · Dmitry Utyuzhnikov**  
ITMO University · NLP course · Autumn 2026

Can a platform hide a plot twist without hiding the rest of the review? We label individual sentences and measure what changes when the classifier sees adjacent sentences, a plot summary or a reviewer's history.

[Datasets](#datasets) · [Full experiments](spoilers.ipynb) · [Kinopoisk only](kinopoisk.ipynb) · [Data access](data/README.md) · [Results](results/)

## Findings

On 65,158 Goodreads test reviews with plot information, adding neighboring sentences raised F1 from **0.2135 to 0.2743**. Plot overlap added 0.0011, with a paired 95% bootstrap interval of [−0.00064, 0.00289]. On the full test, the ensemble with compact BERT reached **0.9351 ROC-AUC**. The full model uses archive-wide reviewer features, including later training reviews. Part II evaluates a past-only alternative.

On Russian reviews, we trained two sentence encoders from scratch and combined their outputs with TF-IDF predictions using CatBoost. All three rows below use thresholds selected on the same AI-assisted validation split.

| Test | Sentences | Spoilers | Lexical F1 | Hybrid F1 | Hybrid ROC-AUC |
|---|---:|---:|---:|---:|---:|
| AI-assisted | 24,064 | 2,018 | 0.5286 | **0.5639** | 0.9184 |
| Manual, main | 652 | 31 | **0.4186** | 0.3864 | 0.8801 |
| Manual, targeted | 445 | 49 | 0.5091 | **0.5872** | 0.8869 |

On the large test the hybrid recovered 52 more spoilers and hid 115 fewer ordinary sentences. The paired 95% interval for ΔF1 was [0.0184, 0.0520]. Both manual intervals include zero. All eight films occur in training. The targeted sample emphasizes two films with major twists.

## Datasets

| Resource | Contents |
|---|---|
| [Kinopoisk Spoilers](https://huggingface.co/datasets/matmatmat3/kinopoisk-spoilers) | 117,831 labeled Russian sentences, context and eight film summaries |
| [Goodreads Plot Enrichment](https://huggingface.co/datasets/matmatmat3/goodreads-plot-enrichment) | Plot texts, summaries and source links for 2,998 editions of 1,783 works |
| [UCSD Book Graph](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/UCSD%20Book%20Graph.html) | Original English reviews and spoiler labels, downloaded separately |

The English enrichment covers 325,174 reviews. Part I compares review sentences to plot_text by edition. Part II uses plot_summary by work for TF-IDF similarity. Both text fields are in editions.parquet. Many entries contain a short summary only. The original reviews must be obtained separately from UCSD.

### Kinopoisk data

The companion **Kinopoisk Spoilers** dataset contains the full Russian inputs. It includes 116,516 AI-assisted and 1,315 manually labeled sentences, their neighbors and eight plot summaries. The larger collection came from a publicly accessible Kinopoisk API. The smaller sample came from blinoff/kinopoisk.

The [loader](scripts/prepare_kinopoisk.py) checks all seven Parquet files, restores the original row order and writes both notebook inputs to data/. No Kinopoisk account, API key or additional text corpus is needed. See [offline installation and split details](data/README.md).

## Run the project

Run commands from the repository root. The notebooks contain saved outputs and Russian commentary. They include plot spoilers.

### 1. Verify predictions without training

With Python 3 and the repository alone, run the following command. It recomputes positive-class F1 and ROC-AUC for the CPU TF-IDF baseline from [saved predictions](results/reference_predictions.csv).

~~~sh
python scripts/verify.py
~~~

The main test has 12 true positives, 11 false positives and 19 false negatives. The resulting F1 is 0.4444. This check covers the sentence-only baseline in Table 7. It does not retrain the ensemble.

### 2. Reproduce the baseline on CPU

Use a fresh virtual environment with Python 3.12. On Windows PowerShell, activate it with .\.venv\Scripts\Activate.ps1 instead of the source command.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-baseline.txt
python scripts/prepare_kinopoisk.py --repo matmatmat3/kinopoisk-spoilers
python scripts/baseline.py
python scripts/verify.py results/baseline_predictions.csv
~~~

This run uses the filtered Russian training pool and chooses the threshold on the 218 manual development sentences. The test and targeted labels are used only for evaluation. The saved CPU run used Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0. Its test ROC-AUC is 0.8664 versus 0.8663 in the original notebook. F1 and confusion counts agree. The requirements files track the original notebook versions.

### 3. Reproduce the hybrid on CPU

Use the same prepared files as in step 2. You can skip training the baseline.

~~~sh
python -m pip install -r requirements-kinopoisk.txt
python -m jupyterlab kinopoisk.ipynb
~~~

Select **Restart Kernel and Run All Cells**. This standalone version of Part V needs only the two Russian input files. It trains the sentence networks, fits the stacking models, selects thresholds and computes paired bootstrap intervals. No pretrained weights or Goodreads downloads are required.

### 4. Run all experiments

For the English experiments, also obtain the [Goodreads inputs](data/README.md#goodreads).

~~~sh
python -m pip install -r requirements.txt
python scripts/prepare_goodreads.py --repo matmatmat3/goodreads-plot-enrichment
python -m jupyterlab spoilers.ipynb
~~~

Run the full notebook in order in one kernel. The original run used Python 3.14.2 and an Apple GPU with 48 GB of unified memory. The complete Goodreads corpus is memory intensive. PyTorch selects CUDA, MPS or CPU for supported sections. Part V uses CPU. The first transformer run downloads weights from Hugging Face. Seeds are fixed to 42 where configured. Numerical results can vary across hardware and libraries.

| Part | Experiment | Saved results |
|---|---|---|
| I | Full Goodreads, context, plot, BERT and borderline predictions | [Base](results/goodreads.csv) · [Context](results/goodreads_context.csv) · [BERT](results/goodreads_bert.csv) |
| II | Unseen books, review splits and reviewer history | [Common test reviews](results/goodreads_splits.csv) |
| III | TF-IDF, E5 and zero-shot or calibrated Qwen3 | [Main](results/manual_test.csv) · [Targeted](results/manual_targeted.csv) |
| IV | Comparison with sentence-only Qwen3 | [Baselines](results/kinopoisk_baselines.csv) |
| V | Transfer to Russian and paired bootstrap | [Transfer](results/kinopoisk_transfer.csv) · [Intervals](results/kinopoisk_intervals.csv) |

Part IV uses the original large split for the large test and a pooled training set with manual development calibration for the small test. Part V removes flagged training and validation groups and keeps the original large test. This explains why the lexical baseline has different scores across tables. Intervals in Part V compare each indicated model to the lexical stack on the same reviews.

## Sources

- [Wan et al. (2019), Fine-Grained Spoiler Detection from Large-Scale Review Corpora](https://aclanthology.org/P19-1248/) introduced Goodreads Spoilers. Test partitions differ across studies.
- [Kinopoisk reviews](https://huggingface.co/datasets/blinoff/kinopoisk) supplied the small manual sample. The large sample was collected separately via a publicly accessible Kinopoisk API.
- Pretrained checkpoints: [compact BERT](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2), [DeBERTa-v3 Small](https://huggingface.co/microsoft/deberta-v3-small), [Base](https://huggingface.co/microsoft/deberta-v3-base), [multilingual E5-small](https://huggingface.co/intfloat/multilingual-e5-small) and [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).
