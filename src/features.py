"""
Feature extraction module for AI-Generated Review Detection.

Features:
- Linguistic features
- TF-IDF features
- Unigrams and bigrams
"""

import re
import numpy as np
import pandas as pd
import nltk

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer


# ============================================================
# NLTK SETUP
# ============================================================

try:
    STOP_WORDS = set(stopwords.words("english"))

except LookupError:
    print("Downloading NLTK stopwords...")
    nltk.download("stopwords", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))


# ============================================================
# LINGUISTIC FEATURE EXTRACTOR
# ============================================================

class LinguisticFeatureExtractor:
    """Extract linguistic features from review text."""

    def __init__(self):
        self.stop_words = STOP_WORDS

    # --------------------------------------------------------
    # Safe text
    # --------------------------------------------------------

    @staticmethod
    def _safe_text(text):
        """Safely convert input to string."""

        if text is None:
            return ""

        try:
            if pd.isna(text):
                return ""
        except Exception:
            pass

        return str(text)

    # --------------------------------------------------------
    # Word count
    # --------------------------------------------------------

    def count_words(self, text):
        text = self._safe_text(text)
        return len(text.split())

    # --------------------------------------------------------
    # Character count
    # --------------------------------------------------------

    def count_characters(self, text):
        text = self._safe_text(text)
        return len(text)

    # --------------------------------------------------------
    # Unique words
    # --------------------------------------------------------

    def count_unique_words(self, text):
        text = self._safe_text(text)

        words = text.lower().split()

        cleaned_words = [
            re.sub(r"[^\w]", "", word)
            for word in words
        ]

        cleaned_words = [
            word
            for word in cleaned_words
            if word
        ]

        return len(set(cleaned_words))

    # --------------------------------------------------------
    # Vocabulary diversity
    # --------------------------------------------------------

    def vocabulary_diversity(self, text):
        """
        Type-Token Ratio:

        unique words / total words
        """

        text = self._safe_text(text)

        words = text.lower().split()

        cleaned_words = [
            re.sub(r"[^\w]", "", word)
            for word in words
        ]

        cleaned_words = [
            word
            for word in cleaned_words
            if word
        ]

        if not cleaned_words:
            return 0.0

        return (
            len(set(cleaned_words))
            / len(cleaned_words)
        )

    # --------------------------------------------------------
    # Average word length
    # --------------------------------------------------------

    def average_word_length(self, text):
        text = self._safe_text(text)

        words = text.split()

        if not words:
            return 0.0

        return (
            sum(len(word) for word in words)
            / len(words)
        )

    # --------------------------------------------------------
    # Sentence count
    # --------------------------------------------------------

    def count_sentences(self, text):
        """
        Count sentences using regex.

        NLTK punkt/punkt_tab is intentionally NOT used.
        """

        text = self._safe_text(text)

        if not text.strip():
            return 0

        sentences = re.split(
            r"[.!?]+",
            text
        )

        sentences = [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

        return len(sentences)

    # --------------------------------------------------------
    # Average sentence length
    # --------------------------------------------------------

    def average_sentence_length(self, text):
        text = self._safe_text(text)

        sentence_count = self.count_sentences(text)

        if sentence_count == 0:
            return 0.0

        return (
            self.count_words(text)
            / sentence_count
        )

    # --------------------------------------------------------
    # Maximum sentence length
    # --------------------------------------------------------

    def max_sentence_length(self, text):
        text = self._safe_text(text)

        if not text.strip():
            return 0

        sentences = re.split(
            r"[.!?]+",
            text
        )

        sentences = [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

        if not sentences:
            return 0

        return max(
            len(sentence.split())
            for sentence in sentences
        )

    # --------------------------------------------------------
    # Punctuation
    # --------------------------------------------------------

    def count_punctuation(
        self,
        text,
        punctuation
    ):
        text = self._safe_text(text)

        return text.count(punctuation)

    def exclamation_mark_count(self, text):
        return self.count_punctuation(
            text,
            "!"
        )

    def question_mark_count(self, text):
        return self.count_punctuation(
            text,
            "?"
        )

    def period_count(self, text):
        return self.count_punctuation(
            text,
            "."
        )

    def ellipsis_count(self, text):
        text = self._safe_text(text)

        return text.count("...")

    # --------------------------------------------------------
    # Stopword frequency
    # --------------------------------------------------------

    def stopword_frequency(self, text):
        text = self._safe_text(text)

        words = text.lower().split()

        if not words:
            return 0.0

        cleaned_words = [
            re.sub(r"[^\w]", "", word)
            for word in words
        ]

        cleaned_words = [
            word
            for word in cleaned_words
            if word
        ]

        if not cleaned_words:
            return 0.0

        stopword_count = sum(
            1
            for word in cleaned_words
            if word in self.stop_words
        )

        return (
            stopword_count
            / len(cleaned_words)
        )

    # --------------------------------------------------------
    # Pronoun count
    # --------------------------------------------------------

    def pronoun_count(self, text):
        text = self._safe_text(text)

        pronouns = {
            "i", "you", "he", "she",
            "it", "we", "they",
            "me", "him", "her",
            "us", "them",
            "my", "your", "his",
            "our", "their",
            "mine", "yours",
            "ours", "theirs"
        }

        words = text.lower().split()

        cleaned_words = [
            re.sub(r"[^\w]", "", word)
            for word in words
        ]

        return sum(
            1
            for word in cleaned_words
            if word in pronouns
        )

    # --------------------------------------------------------
    # Rare word frequency
    # --------------------------------------------------------

    def rare_word_frequency(
        self,
        text,
        word_freq_dict=None
    ):
        text = self._safe_text(text)

        words = text.lower().split()

        if not words:
            return 0.0

        # Simple heuristic when no dictionary exists
        if word_freq_dict is None:

            rare_count = sum(
                1
                for word in words
                if len(
                    re.sub(
                        r"[^\w]",
                        "",
                        word
                    )
                ) > 10
            )

            return (
                rare_count
                / len(words)
            )

        rare_count = sum(
            1
            for word in words
            if word_freq_dict.get(
                word,
                0
            ) < 5
        )

        return (
            rare_count
            / len(words)
        )

    # --------------------------------------------------------
    # Uppercase ratio
    # --------------------------------------------------------

    def uppercase_ratio(self, text):
        text = self._safe_text(text)

        letters = [
            character
            for character in text
            if character.isalpha()
        ]

        if not letters:
            return 0.0

        uppercase_count = sum(
            1
            for character in letters
            if character.isupper()
        )

        return (
            uppercase_count
            / len(letters)
        )

    # --------------------------------------------------------
    # Digit ratio
    # --------------------------------------------------------

    def digit_ratio(self, text):
        text = self._safe_text(text)

        if not text:
            return 0.0

        digit_count = sum(
            1
            for character in text
            if character.isdigit()
        )

        return (
            digit_count
            / len(text)
        )

    # --------------------------------------------------------
    # Extract all features
    # --------------------------------------------------------

    def extract_all_features(self, text):
        text = self._safe_text(text)

        return {

            "word_count":
                self.count_words(text),

            "character_count":
                self.count_characters(text),

            "vocabulary_diversity":
                self.vocabulary_diversity(text),

            "unique_word_count":
                self.count_unique_words(text),

            "avg_word_length":
                self.average_word_length(text),

            "sentence_count":
                self.count_sentences(text),

            "avg_sentence_length":
                self.average_sentence_length(text),

            "max_sentence_length":
                self.max_sentence_length(text),

            "exclamation_count":
                self.exclamation_mark_count(text),

            "question_count":
                self.question_mark_count(text),

            "period_count":
                self.period_count(text),

            "ellipsis_count":
                self.ellipsis_count(text),

            "stopword_frequency":
                self.stopword_frequency(text),

            "pronoun_count":
                self.pronoun_count(text),

            "rare_word_frequency":
                self.rare_word_frequency(text),

            "uppercase_ratio":
                self.uppercase_ratio(text),

            "digit_ratio":
                self.digit_ratio(text)
        }


# ============================================================
# TF-IDF FEATURE EXTRACTOR
# ============================================================

class TfIdfFeatureExtractor:
    """
    TF-IDF feature extractor.

    Uses:
    - Unigrams
    - Bigrams
    """

    def __init__(
        self,
        max_features=3000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        stop_words="english"
    ):

        self.vectorizer = TfidfVectorizer(

            max_features=max_features,

            ngram_range=ngram_range,

            lowercase=True,

            stop_words=stop_words,

            min_df=min_df,

            max_df=max_df,

            sublinear_tf=True
        )

        self.is_fitted = False

    # --------------------------------------------------------
    # Prepare texts
    # --------------------------------------------------------

    @staticmethod
    def _prepare_texts(texts):

        if texts is None:
            return []

        prepared = []

        for text in texts:

            try:

                if pd.isna(text):
                    prepared.append("")

                else:
                    prepared.append(
                        str(text)
                    )

            except Exception:

                prepared.append(
                    str(text)
                )

        return prepared

    # --------------------------------------------------------
    # Fit
    # --------------------------------------------------------

    def fit(self, texts):

        texts = self._prepare_texts(
            texts
        )

        if not texts:

            raise ValueError(
                "Cannot fit TF-IDF because "
                "no text documents were provided."
            )

        try:

            self.vectorizer.fit(
                texts
            )

        except ValueError as error:

            raise ValueError(
                "TF-IDF could not create "
                "a vocabulary. Check your "
                "review text and min_df."
            ) from error

        self.is_fitted = True

        vocabulary_size = len(
            self.vectorizer
            .get_feature_names_out()
        )

        print(
            f"✅ TF-IDF fitted on "
            f"{len(texts):,} texts"
        )

        print(
            f"Vocabulary size: "
            f"{vocabulary_size:,}"
        )

        return self

    # --------------------------------------------------------
    # Transform
    # --------------------------------------------------------

    def transform(self, texts):

        if not self.is_fitted:

            raise ValueError(
                "TF-IDF vectorizer is not fitted. "
                "Call fit() first."
            )

        texts = self._prepare_texts(
            texts
        )

        return self.vectorizer.transform(
            texts
        )

    # --------------------------------------------------------
    # Fit transform
    # --------------------------------------------------------

    def fit_transform(self, texts):

        texts = self._prepare_texts(
            texts
        )

        self.fit(texts)

        return self.transform(
            texts
        )

    # --------------------------------------------------------
    # Feature names
    # --------------------------------------------------------

    def get_feature_names(self):

        if not self.is_fitted:

            raise ValueError(
                "TF-IDF vectorizer is not fitted."
            )

        return (
            self.vectorizer
            .get_feature_names_out()
        )

    # --------------------------------------------------------
    # Top features
    # --------------------------------------------------------

    def get_top_features(
        self,
        text,
        n=10
    ):

        if not self.is_fitted:

            raise ValueError(
                "TF-IDF vectorizer is not fitted."
            )

        text = (
            ""
            if pd.isna(text)
            else str(text)
        )

        vector = (
            self.vectorizer
            .transform([text])
        )

        scores = vector.toarray()[0]

        feature_names = (
            self.get_feature_names()
        )

        indices = np.argsort(
            scores
        )[::-1]

        top_features = []

        for index in indices:

            score = scores[index]

            if score <= 0:
                continue

            top_features.append(
                (
                    feature_names[index],
                    float(score)
                )
            )

            if len(top_features) >= n:
                break

        return top_features


# ============================================================
# DATAFRAME FEATURE EXTRACTION
# ============================================================

def extract_linguistic_features_dataframe(
    df,
    text_column="cleaned_text"
):
    """
    Extract linguistic features
    from a DataFrame.
    """

    if text_column not in df.columns:

        raise ValueError(
            f"Column '{text_column}' "
            "does not exist in DataFrame."
        )

    extractor = (
        LinguisticFeatureExtractor()
    )

    feature_rows = []

    for text in df[text_column]:

        feature_rows.append(
            extractor.extract_all_features(
                text
            )
        )

    return pd.DataFrame(
        feature_rows
    )


# ============================================================
# SIMPLE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("FEATURE EXTRACTION TEST")
    print("=" * 60)

    test_reviews = [

        "Battery life is great! "
        "Amazing product with excellent performance.",

        "Good phone, works well. "
        "No issues with the battery.",

        "I really like this product "
        "and recommend it to everyone."
    ]

    # --------------------------------------------------------
    # Linguistic test
    # --------------------------------------------------------

    extractor = (
        LinguisticFeatureExtractor()
    )

    for i, review in enumerate(
        test_reviews,
        1
    ):

        print(
            f"\nReview {i}:"
        )

        features = (
            extractor.extract_all_features(
                review
            )
        )

        for name, value in features.items():

            if isinstance(
                value,
                float
            ):

                print(
                    f"{name}: "
                    f"{value:.4f}"
                )

            else:

                print(
                    f"{name}: "
                    f"{value}"
                )

    # --------------------------------------------------------
    # TF-IDF test
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("TF-IDF TEST")
    print("=" * 60)

    tfidf = TfIdfFeatureExtractor(
        max_features=100,
        ngram_range=(1, 2),
        min_df=1
    )

    matrix = tfidf.fit_transform(
        test_reviews
    )

    print(
        "TF-IDF matrix shape:",
        matrix.shape
    )

    print(
        "Number of features:",
        len(tfidf.get_feature_names())
    )

    print(
        "\nTop features:"
    )

    for review in test_reviews:

        print(
            tfidf.get_top_features(
                review,
                n=5
            )
        )

    print("\n" + "=" * 60)
    print("✅ FEATURE EXTRACTION TEST COMPLETE")
    print("=" * 60)