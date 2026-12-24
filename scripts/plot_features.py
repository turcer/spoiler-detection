"""Match Goodreads review features to the public plot enrichment."""
from collections import Counter
from hashlib import sha256
import re

from sklearn.feature_extraction.text import TfidfVectorizer


def key(term):
    return sha256(term.encode('utf-8')).hexdigest()[:24]


def summary_terms(text):
    analyzer = TfidfVectorizer(ngram_range=(1, 2)).build_analyzer()
    counts = Counter(map(key, analyzer(text)))
    return " ".join(token for token, n in sorted(counts.items()) for _ in range(n))


def plot_terms(text):
    return " ".join(key(term) for term in re.findall('[a-z]+', text.lower()))
