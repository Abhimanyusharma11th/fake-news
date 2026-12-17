"""Text preprocessing for the fake news classifier."""
import re

import nltk
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

try:
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words("english"))
except LookupError:
    try:
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        STOPWORDS = set(stopwords.words("english"))
    except Exception:
        # Fall back to scikit-learn's stopword list if NLTK data is unavailable
        STOPWORDS = set(ENGLISH_STOP_WORDS)

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"<.*?>")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_stemmer = PorterStemmer()


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/HTML/punctuation/digits, remove stopwords and stem."""
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    tokens = [tok for tok in text.split() if tok not in STOPWORDS and len(tok) > 2]
    return " ".join(_stemmer.stem(tok) for tok in tokens)
