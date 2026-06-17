"""
ner.py — Named Entity Recognition + TF-IDF Keyword Extraction.

Uses SpaCy NER (en_core_web_sm) for entity extraction and
sklearn TF-IDF for per-sender keyword extraction.
"""

import logging
import pandas as pd
from collections import defaultdict, Counter

logger = logging.getLogger(__name__)


# Noise patterns to filter from NER results
_NER_NOISE = {
    'media', 'omitted', 'image', 'video', 'audio', 'sticker',
    'gif', 'document', 'contact', 'card', 'poll', 'whatsapp',
    'http', 'https', 'www', 'com', 'org', 'net',
    'bro', 'bhai', 'yaar', 'dude', 'guys',
    'ok', 'lol', 'haha', 'hmm', 'ohh', 'ahh',
    'pm', 'am', 'today', 'tomorrow', 'yesterday',
}


def _load_spacy():
    """Load spaCy model, download if not available."""
    try:
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            from spacy.cli import download
            download("en_core_web_sm")
            nlp = spacy.load("en_core_web_sm")
        return nlp
    except Exception as e:
        logger.error(f"Failed to load spaCy: {e}")
        return None


def _is_valid_entity(text: str, label: str) -> bool:
    """Filter out noisy or meaningless entities."""
    text_lower = text.lower().strip()

    # Too short or too long
    if len(text_lower) < 2 or len(text_lower) > 60:
        return False

    # Pure numbers (except dates)
    if label != 'DATE' and text_lower.replace(' ', '').isdigit():
        return False

    # Noise words
    if text_lower in _NER_NOISE:
        return False

    # Contains only special characters
    if not any(c.isalpha() for c in text_lower):
        return False

    return True


def extract_entities(df: pd.DataFrame) -> dict:
    """
    Run SpaCy NER on individual messages to extract named entities.

    Processes each message independently to maintain sentence boundaries
    and avoid cross-message false positives.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'message' column

    Returns
    -------
    dict
        {"PERSON": [...], "GPE": [...], "DATE": [...], "ORG": [...]}
    """
    entity_counts = {
        "PERSON": Counter(),
        "GPE": Counter(),
        "DATE": Counter(),
        "ORG": Counter(),
    }

    nlp = _load_spacy()
    if nlp is None:
        return {k: [] for k in entity_counts}

    # Process each message individually to preserve sentence boundaries
    messages = df['message'].dropna().astype(str).tolist()

    # Filter out media/system messages and very short messages
    messages = [
        msg for msg in messages
        if len(msg) > 5 and '<media' not in msg.lower() and 'omitted' not in msg.lower()
    ]

    # Process in batches using nlp.pipe for efficiency
    batch_size = 500
    for i in range(0, len(messages), batch_size):
        batch = messages[i:i + batch_size]
        try:
            for doc in nlp.pipe(batch, batch_size=50, disable=['lemmatizer']):
                for ent in doc.ents:
                    if ent.label_ in entity_counts:
                        entity_text = ent.text.strip()
                        if _is_valid_entity(entity_text, ent.label_):
                            # Normalize: title case for PERSON, GPE, ORG
                            if ent.label_ in ('PERSON', 'GPE', 'ORG'):
                                entity_text = entity_text.title()
                            entity_counts[ent.label_][entity_text] += 1
        except Exception as e:
            logger.warning(f"NER batch processing failed: {e}")
            continue

    # Return top entities sorted by frequency (most common first)
    # Filter entities that appear only once (likely noise)
    result = {}
    for label, counter in entity_counts.items():
        # For PERSON and ORG, require at least 2 mentions to reduce noise
        min_count = 2 if label in ('PERSON', 'ORG') else 1
        filtered = [
            entity for entity, count in counter.most_common(30)
            if count >= min_count
        ]
        result[label] = filtered

    return result


def extract_keywords(df: pd.DataFrame, top_n: int = 10) -> dict:
    """
    Extract top TF-IDF keywords per sender.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'sender' and 'clean_message' columns
    top_n : int
        Number of top keywords to extract per sender

    Returns
    -------
    dict
        {"sender_name": [word1, word2, ...], ...}
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    keywords = {}

    for sender in df['sender'].unique():
        sender_msgs = df[df['sender'] == sender]['clean_message'].dropna()
        sender_text = [msg for msg in sender_msgs if isinstance(msg, str) and msg.strip()]

        # Need at least 3 messages for meaningful TF-IDF
        if len(sender_text) < 3:
            keywords[sender] = []
            continue

        try:
            vectorizer = TfidfVectorizer(
                max_features=100,
                max_df=1.0,
                min_df=1,
                stop_words='english',
            )
            tfidf_matrix = vectorizer.fit_transform(sender_text)
            feature_names = vectorizer.get_feature_names_out()

            if len(feature_names) == 0:
                keywords[sender] = []
                continue

            # Sum TF-IDF scores across all documents for this sender
            scores = tfidf_matrix.sum(axis=0).A1
            top_indices = scores.argsort()[-top_n:][::-1]
            top_keywords = [feature_names[i] for i in top_indices]

            keywords[sender] = top_keywords
        except Exception as e:
            logger.warning(f"TF-IDF failed for {sender}: {e}")
            keywords[sender] = []

    return keywords
