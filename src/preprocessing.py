"""
Text preprocessing module for review cleaning.

Functions:
- clean_text: Main preprocessing function
- remove_html: Remove HTML tags
- remove_special_characters: Clean special chars
- normalize_whitespace: Fix spacing
"""

import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords

# Download NLTK data (run once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Get English stopwords
STOP_WORDS = set(stopwords.words('english'))


def remove_html(text):
    """Remove HTML tags from text."""
    return re.sub(r'<[^>]+>', '', text)


def remove_urls(text):
    """Remove URLs from text."""
    return re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)


def remove_email(text):
    """Remove email addresses from text."""
    return re.sub(r'\S+@\S+', '', text)


def remove_special_characters(text, keep_punctuation=True):
    """
    Remove special characters.
    
    Args:
        text: Input text
        keep_punctuation: If True, keep . ! ? , etc.
    """
    if keep_punctuation:
        # Keep letters, numbers, spaces, and basic punctuation
        text = re.sub(r'[^a-zA-Z0-9\s\.!?,;:\'\"-]', '', text)
    else:
        # Remove all special characters
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    
    return text


def normalize_whitespace(text):
    """Remove extra spaces and newlines."""
    text = re.sub(r'\s+', ' ', text)  # Replace multiple spaces with one
    return text.strip()


def lowercase_text(text):
    """Convert text to lowercase."""
    return text.lower()


def remove_numbers(text, remove=False):
    """
    Remove numbers from text.
    
    Args:
        remove: If True, remove numbers. If False, keep them.
    """
    if remove:
        return re.sub(r'\d+', '', text)
    else:
        return text


def tokenize_words(text):
    """Split text into words."""
    return word_tokenize(text)


def tokenize_sentences(text):
    """Split text into sentences."""
    return sent_tokenize(text)


def remove_stopwords(tokens, remove=True):
    """
    Remove stop words (common words like 'the', 'a', 'is').
    
    Args:
        tokens: List of word tokens
        remove: If True, remove stopwords. If False, keep all.
    """
    if remove:
        return [word for word in tokens if word.lower() not in STOP_WORDS]
    else:
        return tokens


def clean_text(
    text,
    lowercase=True,
    remove_html_tags=True,
    remove_urls_flag=True,
    remove_emails_flag=True,
    remove_special=True,
    normalize_space=True,
    keep_punctuation=True,
    keep_numbers=True
):
    """
    Main preprocessing function.
    
    Applies all preprocessing steps in order.
    
    Args:
        text: Input review text
        lowercase: Convert to lowercase
        remove_html_tags: Remove HTML tags
        remove_urls_flag: Remove URLs
        remove_emails_flag: Remove emails
        remove_special: Remove special characters
        normalize_space: Remove extra spaces
        keep_punctuation: Keep punctuation marks
        keep_numbers: Keep numbers
    
    Returns:
        Cleaned text
    """
    # 1. Remove HTML
    if remove_html_tags:
        text = remove_html(text)
    
    # 2. Remove URLs
    if remove_urls_flag:
        text = remove_urls(text)
    
    # 3. Remove emails
    if remove_emails_flag:
        text = remove_email(text)
    
    # 4. Lowercase
    if lowercase:
        text = lowercase_text(text)
    
    # 5. Remove special characters
    if remove_special:
        text = remove_special_characters(text, keep_punctuation=keep_punctuation)
    
    # 6. Remove numbers
    if not keep_numbers:
        text = remove_numbers(text, remove=True)
    
    # 7. Normalize whitespace
    if normalize_space:
        text = normalize_whitespace(text)
    
    return text


def preprocess_batch(texts, **kwargs):
    """
    Preprocess multiple texts at once.
    
    Args:
        texts: List of review texts
        **kwargs: Arguments to pass to clean_text()
    
    Returns:
        List of cleaned texts
    """
    return [clean_text(text, **kwargs) for text in texts]


if __name__ == "__main__":
    # Test preprocessing with example reviews
    print("=" * 60)
    print("PREPROCESSING TEST")
    print("=" * 60)
    
    test_reviews = [
        "Battery life is GREAT!!! Visit http://example.com for more. Email: test@test.com",
        "This EXCEPTIONAL product   offers   outstanding performance!!!",
        "Good phone, works well. No issues so far.",
    ]
    
    for i, review in enumerate(test_reviews, 1):
        print(f"\nOriginal Review {i}:")
        print(f"  {review}")
        print(f"\nCleaned Review {i}:")
        cleaned = clean_text(review)
        print(f"  {cleaned}")
        print("-" * 60)
    
    print("\n✅ Preprocessing test complete")