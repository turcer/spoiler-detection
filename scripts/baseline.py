"""Reproduce the sentence-only TF-IDF row from Table 7 on CPU."""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support, roc_auc_score

root = Path(__file__).resolve().parents[1]
data = root / "data"


def indices(df, part):
    return np.flatnonzero(df.part.eq(part) & df.y.notna())


def optimum(y, score):
    p, r, thresholds = precision_recall_curve(y, score)
    f1 = 2 * p * r / (p + r + 1e-12)
    best = f1[:-1].argmax()
    return f1[best], thresholds[best]


def linear(df, train, features):
    model = LogisticRegression(C=3, class_weight={0: 1, 1: 4}, max_iter=250)
    model.fit(features[train], df.y.iloc[train])
    return model.predict_proba(features)[:, 1]


def metrics(y, score, pred):
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
    hits = int(y[pred].sum())
    return [p, r, f1, roc_auc_score(y, score), hits, pred.sum() - hits]


def phrases(text):
    words = re.findall(r'\w+', text.lower().replace('ё', 'е'))
    return {tuple(words[i:i+9]) for i in range(len(words)-8)}


def main():
    gold = pd.read_csv(data / 'kinopoisk_final.csv', keep_default_na=False)
    source = pd.read_json(data / 'Kinopoisk_sentences.jsonl', lines=True)
    film_ids = source.set_index('film').film_id.to_dict()
    gold['work'] = gold.item_id.map(film_ids)
    reference = set().union(*gold.groupby('review_id').sentence.agg(' '.join).map(phrases))
    full = source.groupby('review_id').text.agg(' '.join)
    overlap = full[full.map(lambda text: not reference.isdisjoint(phrases(text)))]
    blocked = source.loc[source.review_id.isin(overlap.index), 'split_group']
    pool = source[(source.kind == 'sentence') & ~source.split_group.isin(blocked)]
    pool = pool.rename(columns={'film_id': 'work', 'text': 'sentence'}).assign(split='train')
    cols = ['review_id', 'work', 'sentence', 'label', 'split']
    sample = pd.concat([pool[cols], gold[cols]], ignore_index=True).rename(
        columns={'review_id': 'review', 'sentence': 'text', 'label': 'y', 'split': 'part'})
    assert sample.groupby('review').part.nunique().max() == 1
    train_ids = indices(sample, 'train')
    dev_ids = indices(sample, 'dev')

    print('Excluded reviews after grouping:', source.review_id.nunique() - pool.review_id.nunique())
    print('Labeled training sentences:', len(train_ids))

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100000,
                            sublinear_tf=True, dtype=np.float32)
    tfidf.fit(sample.text.iloc[train_ids])
    score = linear(sample, train_ids, tfidf.transform(sample.text))
    _, threshold = optimum(sample.y.iloc[dev_ids], score[dev_ids])
    print(f"Threshold on dev: {threshold:.6f}")
    out = gold[["sentence_id", "split", "label"]].copy()
    out["score"] = score[len(pool):]
    out["prediction"] = (out.score >= threshold).astype(int)
    for split_name in ["test", "targeted"]:
        ix = indices(sample, split_name)
        p, r, f, auc, tp, fp = metrics(sample.y.iloc[ix], score[ix], score[ix] >= threshold)
        print(f"{split_name}: P={p:.4f} R={r:.4f} F1={f:.4f} AUC={auc:.4f} TP={tp} FP={fp}")
    out.to_csv(root / "results" / "baseline_predictions.csv", index=False)


if __name__ == "__main__":
    main()
