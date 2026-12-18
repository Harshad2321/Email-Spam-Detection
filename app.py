from pathlib import Path
import pickle
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ps = PorterStemmer()


@st.cache_resource
def ensure_nltk_data() -> set[str]:
    """Download required NLTK corpora if missing and return English stopwords."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)
    return set(stopwords.words("english"))


@st.cache_resource
def load_artifacts():
    """Load the fitted TF-IDF vectorizer and spam classifier model."""
    with open(BASE_DIR / "vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open(BASE_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    return tfidf, model


def transform_text(text: str, stop_words: set[str]) -> str:
    """Lowercase, tokenize, filter stopwords/punctuation, and stem text."""
    tokens = nltk.word_tokenize(text.lower())
    alnum_tokens = [tok for tok in tokens if tok.isalnum()]
    filtered = [
        tok for tok in alnum_tokens
        if tok not in stop_words and tok not in string.punctuation
    ]
    return " ".join(ps.stem(tok) for tok in filtered)


def main() -> None:
    st.set_page_config(
        page_title="Email/SMS Spam Classifier",
        page_icon="📧",
        layout="centered",
    )

    st.title("📧 Email/SMS Spam Classifier")
    st.write("Paste an email or SMS message below to check whether it is spam.")

    stop_words = ensure_nltk_data()
    tfidf, model = load_artifacts()

    input_sms = st.text_area(
        "Enter the message",
        height=150,
        placeholder="e.g., Congratulations! You have won a $1,000 gift card. Click here to claim...",
    )

    if st.button("Predict", type="primary"):
        if not input_sms.strip():
            st.warning("Please enter a message before clicking Predict.")
            return

        transformed_sms = transform_text(input_sms, stop_words)
        vector_input = tfidf.transform([transformed_sms])
        result = model.predict(vector_input)[0]

        confidence = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(vector_input)[0]
            confidence = float(proba[int(result)])

        if result == 1:
            msg = "Spam"
            if confidence is not None:
                msg += f" ({confidence:.1%} confidence)"
            st.error(msg)
        else:
            msg = "Not Spam"
            if confidence is not None:
                msg += f" ({confidence:.1%} confidence)"
            st.success(msg)


if __name__ == "__main__":
    main()
