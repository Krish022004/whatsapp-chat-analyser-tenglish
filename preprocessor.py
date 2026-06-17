"""
preprocessor.py — Clean and prepare messages for NLP analysis.

Handles emoji extraction, text cleaning, tokenization, lemmatization,
and Tenglish/code-mixed language detection.
"""

import re
import logging
import pandas as pd
import emoji
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Ensure NLTK data is available
for resource in ['punkt', 'punkt_tab', 'stopwords', 'wordnet',
                 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng']:
    try:
        nltk.data.find(f'tokenizers/{resource}' if 'punkt' in resource
                       else f'corpora/{resource}' if resource in ('stopwords', 'wordnet')
                       else f'taggers/{resource}')
    except LookupError:
        nltk.download(resource, quiet=True)

logger = logging.getLogger(__name__)

# ── Extended Tenglish / Telugu-origin word list (120+ words) ──────────
# Covers common WhatsApp Telugu-English code-mixed vocabulary:
# pronouns, verbs, adjectives, slang, fillers, and conversational words.
TELUGU_WORDS = {
    # Pronouns & address
    "nenu", "nuvvu", "meeru", "mee", "maa", "vaadu", "aayana",
    "thanu", "nee", "na", "manam", "tanu",

    # Common verbs (Tenglish forms)
    "chesanu", "chesav", "chesamu", "chestunna", "chestunnav",
    "chestunnaru", "cheyyali", "chesthe", "chesindi", "cheyyalani",
    "cheyyatam", "chesukuntanu", "chesukuntav", "cheyyagalava",
    "avutundi", "avutunna", "avutunnav", "avutunnaru",
    "aiindi", "aipoindi", "ayyamu", "ayyadu", "ayyaru", "aiindha",
    "aiyledu", "aiipoyanu",
    "veltunna", "vachestanu", "vachestunna", "vachay", "vacchindi",
    "vacchay", "vastunnay",
    "unna", "unnav", "undi", "unnaru", "unnay", "untey",
    "ledu", "leka", "lekapote",
    "cheppav", "cheppandi", "cheppu", "cheppindi", "cheppali",
    "teestunaanu", "testaadi",
    "matladina", "matladali",
    "kavala", "kavali",
    "ravu", "ravali", "ravatledu",
    "pani", "paduthundi",
    "kanipistundi", "kanipistuundi",

    # Adjectives / feelings
    "baaga", "baagu", "chala", "manchi", "super",
    "correct", "koncham",
    "happy", "sad",  # used in Tenglish context
    "excited", "grateful", "proud", "confident",
    "stressed", "frustrated", "tired", "boring", "annoying",
    "anxious", "worried", "hopeless", "helpless", "broken",
    "demotivated", "disappointed", "exhausted", "irritated",
    "motivated", "relaxed", "energetic", "productive",

    # Slang / fillers / address forms
    "ra", "da", "re", "le", "la", "na",
    "bro", "yaar", "machan", "anna", "akka",
    "enti", "ante", "ala", "ela", "emo",
    "kadhu", "aithe", "bokka", "abba", "ayyo",
    "inka", "kuda", "ala", "ila", "alage",
    "antava", "antaru", "antunnav",
    "ivvandi", "ivvu",

    # Common Tenglish nouns / phrases
    "gurinchi", "kosam", "lo", "ki", "tho",
    "paniki", "daggara",
    "tension", "chill",
    "filter", "feeling",
    "result", "placement", "internship", "hackathon",
    "hostel", "canteen", "mess",
    "gym", "outing",
    "chaduvu", "paduvu",

    # Temporal words (used frequently in Tenglish)
    "tomorrow", "today", "morning", "evening", "tonight",
    "yesterday", "weekend",

    # More verbs / forms
    "chesukoni", "cheyyakunda", "avvaledu", "avvatledu",
    "ravanledu", "chesina", "rasanu",
    "share", "download", "submit", "attend", "prepare",
    "ignore", "behave", "announce", "cancel",
    "pay", "register", "fix", "join",
}

# Common English stopwords set (loaded once)
try:
    STOP_WORDS = set(stopwords.words('english'))
except Exception:
    STOP_WORDS = set()

# Lemmatizer instance
LEMMATIZER = WordNetLemmatizer()


def extract_emojis(text: str) -> list:
    """Extract all emojis from a text string."""
    return [char for char in text if char in emoji.EMOJI_DATA]


def detect_language(text: str) -> str:
    """
    Detect language of a message.

    Returns
    -------
    str
        'en' for English, 'te' for Telugu-origin, 'mixed' for code-mixed
    """
    if not text or not text.strip():
        return 'en'

    words = re.findall(r'[a-zA-Z]+', text.lower())
    if not words:
        return 'en'

    telugu_count = sum(1 for w in words if w in TELUGU_WORDS)
    english_count = len(words) - telugu_count

    if telugu_count == 0:
        return 'en'
    elif english_count == 0:
        return 'te'
    elif telugu_count >= 1 and english_count >= 1:
        return 'mixed'
    else:
        return 'en'


def _clean_text(text: str) -> str:
    """Clean a single message text for NLP processing."""
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)
    # Remove phone numbers
    text = re.sub(r'\+?\d[\d\s\-]{8,}\d', '', text)
    # Remove emojis
    text = emoji.replace_emoji(text, replace='')
    # Lowercase
    text = text.lower()
    # Remove special characters but keep spaces and basic punctuation
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _tokenize_and_lemmatize(text: str) -> str:
    """Tokenize, remove stop words, and lemmatize text."""
    if not text.strip():
        return ''

    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()

    # Remove stop words and lemmatize
    cleaned_tokens = []
    for token in tokens:
        if token.lower() not in STOP_WORDS and len(token) > 1:
            try:
                lemma = LEMMATIZER.lemmatize(token.lower())
                cleaned_tokens.append(lemma)
            except Exception:
                cleaned_tokens.append(token.lower())

    return ' '.join(cleaned_tokens)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the parsed chat DataFrame for NLP analysis.

    Adds columns:
    - emojis: list of emojis in the message
    - clean_message: cleaned, tokenized, lemmatized text
    - detected_lang: language detection (en/te/mixed)
    - code_mixed: boolean flag for code-mixed messages

    Parameters
    ----------
    df : pd.DataFrame
        Parsed chat DataFrame from parser.py

    Returns
    -------
    pd.DataFrame
        DataFrame with additional NLP-ready columns
    """
    if df.empty:
        df['emojis'] = []
        df['clean_message'] = ''
        df['detected_lang'] = 'en'
        df['code_mixed'] = False
        return df

    # Extract emojis before cleaning
    df['emojis'] = df['message'].apply(
        lambda x: extract_emojis(str(x)) if pd.notna(x) else []
    )

    # Detect language
    df['detected_lang'] = df['message'].apply(
        lambda x: detect_language(str(x)) if pd.notna(x) else 'en'
    )

    # Flag code-mixed messages
    df['code_mixed'] = df['detected_lang'] == 'mixed'

    # Clean messages
    clean_messages = []
    for idx, row in df.iterrows():
        try:
            msg = str(row['message']) if pd.notna(row['message']) else ''
            if row.get('is_media', False):
                clean_messages.append('')
                continue

            cleaned = _clean_text(msg)
            final = _tokenize_and_lemmatize(cleaned)
            clean_messages.append(final)
        except Exception as e:
            logger.warning(f"Failed to preprocess message at index {idx}: {e}")
            clean_messages.append('')

    df['clean_message'] = clean_messages

    return df
