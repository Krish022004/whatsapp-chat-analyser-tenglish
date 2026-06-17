"""
sentiment.py — Four-layer sentiment analysis with mental health monitoring.

Layer 1: Twitter RoBERTa transformer (cardiffnlp/twitter-roberta-base-sentiment-latest)
Layer 2: Emoji sentiment scoring
Layer 3: Tenglish keyword sentiment boost
Layer 4: Sarcasm detection via text-emoji mismatch
Bonus: Mental health flag based on sustained negative patterns + distress keywords
"""

import streamlit as st
import pandas as pd
import numpy as np
import logging
import os

logger = logging.getLogger(__name__)

# ── Emoji sentiment mappings ─────────────────────────────────────────

POSITIVE_EMOJIS = {'😊', '😂', '🥰', '❤️', '👍', '🎉', '😍', '🙌',
                   '💪', '🔥', '👏', '🥳', '😄', '😁', '🤗', '💕',
                   '✨', '🌟', '💯', '🇮🇳', '📚', '🍕', '🎊', '🏆',
                   '🎓', '😴', '💖', '🤩', '😎', '🙏'}
NEGATIVE_EMOJIS = {'😢', '😡', '🤬', '😭', '💔', '😤', '👎', '😒',
                   '😰', '😥', '😠', '🤮', '😞', '😩', '😫', '😔',
                   '🥺', '😿', '💀', '☹️'}

# ── Tenglish sentiment keywords ──────────────────────────────────────
# Extracted from tenglish_sentiment_dataset.csv patterns

TENGLISH_POSITIVE = {
    'baaga', 'super', 'manchi', 'happy', 'excited', 'grateful',
    'proud', 'confident', 'motivated', 'relaxed', 'energetic',
    'productive', 'enjoy', 'enjoyed', 'interesting', 'helpful',
    'appreciate', 'inspiring', 'amazing', 'awesome', 'cool',
    'lucky', 'relief', 'smooth', 'fun', 'sweet', 'strong',
    'improve', 'satisfied', 'content', 'creative', 'smart',
    'positive', 'set', 'clean', 'correct', 'thrilling',
    'epic', 'admirable', 'supportive',
}
TENGLISH_NEGATIVE = {
    'frustrated', 'frustrating', 'stressed', 'disappointed',
    'boring', 'bore', 'sad', 'hurt', 'alone', 'demotivated',
    'anxious', 'worried', 'hopeless', 'helpless', 'broken',
    'tired', 'exhausted', 'irritated', 'angry', 'unfair',
    'painful', 'waste', 'wrong', 'bad', 'rough', 'terrible',
    'guilty', 'toxic', 'overthink', 'embarrassed', 'selfish',
    'dark', 'dull', 'worst', 'low', 'regret', 'failures',
    'rejected', 'overwhelmed', 'cry', 'deprivation', 'fed',
    'disaster', 'annoying', 'blame',
}

# ── Distress keywords for mental health monitoring ───────────────────

DISTRESS_KEYWORDS_EN = {
    'hopeless', 'helpless', 'worthless', 'broken', 'alone',
    'nobody understands', 'dark thoughts', 'give up', 'cant take',
    'ending it', 'no point', 'want to die', 'kill myself',
    'suicidal', 'self harm', 'cutting', 'overdose',
    'depressed', 'depression', 'anxiety', 'panic attack',
    'cant sleep', 'insomnia', 'nightmare', 'crying',
    'nobody cares', 'dont care anymore', 'tired of living',
    'fed up', 'cant do this', 'falling apart',
}
DISTRESS_KEYWORDS_TE = {
    'helpless', 'overthink', 'broken', 'hurt', 'dark thoughts',
    'hopeless', 'fed up', 'waste', 'alone', 'anxious',
    'negative thoughts', 'sad', 'painful', 'cry',
    'sleep ledu', 'tension', 'worst', 'low energy',
    'chala bad', 'emi okay ledu', 'emi cheyyaleni',
}


# ── Model loading ────────────────────────────────────────────────────

@st.cache_resource
def load_sentiment_model():
    """Load the Twitter RoBERTa sentiment model. Cached across reruns."""
    try:
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        logger.info(f"Loading Twitter RoBERTa sentiment model on device {device}")

        classifier = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            device=device,
            truncation=True,
            max_length=512,
        )
        return classifier
    except Exception as e:
        logger.error(f"Failed to load sentiment model: {e}")
        return None


# ── Layer functions ──────────────────────────────────────────────────

def _roberta_sentiment(texts: list, classifier) -> list:
    """
    Run Twitter RoBERTa sentiment on a batch of texts.
    Returns list of (score, label) tuples.
    Model outputs: negative, neutral, positive with scores.
    """
    if classifier is None:
        return [(0.0, 'Neutral')] * len(texts)

    results = []
    try:
        # Clean texts for the model
        clean = [str(t)[:512] if t else "" for t in texts]
        preds = classifier(clean, batch_size=32)

        for pred in preds:
            label = pred['label'].lower()
            score = pred['score']

            if label == 'positive':
                results.append((score, 'Positive'))
            elif label == 'negative':
                results.append((-score, 'Negative'))
            else:
                results.append((0.0, 'Neutral'))
    except Exception as e:
        logger.warning(f"RoBERTa sentiment batch failed: {e}")
        results = [(0.0, 'Neutral')] * len(texts)

    return results


def _emoji_sentiment(emojis: list) -> float:
    """Calculate average emoji sentiment from a list of emojis."""
    if not emojis:
        return 0.0

    scores = []
    for em in emojis:
        if em in POSITIVE_EMOJIS:
            scores.append(1.0)
        elif em in NEGATIVE_EMOJIS:
            scores.append(-1.0)
        else:
            scores.append(0.0)

    return np.mean(scores) if scores else 0.0


def _tenglish_boost(message: str) -> float:
    """
    Compute a Tenglish sentiment boost from keyword presence.
    Returns a value between -0.3 and +0.3.
    """
    if not message:
        return 0.0

    words = set(message.lower().split())
    pos_count = len(words & TENGLISH_POSITIVE)
    neg_count = len(words & TENGLISH_NEGATIVE)

    if pos_count == 0 and neg_count == 0:
        return 0.0

    # Normalize: scale to [-0.3, +0.3]
    total = pos_count + neg_count
    ratio = (pos_count - neg_count) / total
    return ratio * 0.3


def _detect_sarcasm(text_score: float, emoji_score: float) -> bool:
    """Detect possible sarcasm via text-vs-emoji mismatch."""
    # Strong positive text but negative emojis
    if text_score > 0.3 and emoji_score < -0.3:
        return True
    # Strong negative text but positive emojis
    if text_score < -0.3 and emoji_score > 0.3:
        return True
    return False


def _label_sentiment(score: float) -> str:
    """Assign sentiment label from final score."""
    if score > 0.15:
        return 'Positive'
    elif score < -0.15:
        return 'Negative'
    else:
        return 'Neutral'


# ── Main analysis function ───────────────────────────────────────────

def analyze_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run four-layer sentiment analysis on the DataFrame.

    Layer 1: Twitter RoBERTa transformer score
    Layer 2: Emoji sentiment
    Layer 3: Tenglish keyword boost
    Layer 4: Sarcasm detection

    Adds columns:
    - roberta_score: RoBERTa sentiment score (-1 to +1)
    - emoji_sentiment: Average emoji sentiment (-1 to +1)
    - tenglish_boost: Tenglish keyword sentiment adjustment
    - final_score: Weighted combination
    - sentiment_label: Positive / Negative / Neutral
    - is_sarcasm: Boolean flag for possible sarcasm

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed DataFrame with 'message' and 'emojis' columns

    Returns
    -------
    pd.DataFrame
        DataFrame with sentiment columns added
    """
    if df.empty:
        for col in ['roberta_score', 'emoji_sentiment', 'tenglish_boost',
                     'final_score', 'sentiment_label', 'is_sarcasm']:
            df[col] = None
        return df

    # Load model
    classifier = load_sentiment_model()

    # Layer 1 — Twitter RoBERTa
    messages = df['message'].fillna('').tolist()
    roberta_results = _roberta_sentiment(messages, classifier)
    df['roberta_score'] = [r[0] for r in roberta_results]

    # Layer 2 — Emoji sentiment
    df['emoji_sentiment'] = df['emojis'].apply(
        lambda x: _emoji_sentiment(x) if isinstance(x, list) else 0.0
    )

    # Layer 3 — Tenglish keyword boost
    df['tenglish_boost'] = df['message'].apply(
        lambda x: _tenglish_boost(str(x)) if pd.notna(x) else 0.0
    )

    # Layer 4 — Sarcasm detection (text vs emoji mismatch)
    df['is_sarcasm'] = df.apply(
        lambda row: _detect_sarcasm(row['roberta_score'], row['emoji_sentiment']),
        axis=1
    )

    # Final weighted score:
    # 60% RoBERTa + 20% Emoji + 20% Tenglish boost
    df['final_score'] = (
        0.6 * df['roberta_score'] +
        0.2 * df['emoji_sentiment'] +
        0.2 * df['tenglish_boost']
    )

    # Adjust for sarcasm: flip the score if sarcasm detected
    sarcasm_mask = df['is_sarcasm'] == True
    df.loc[sarcasm_mask, 'final_score'] = -df.loc[sarcasm_mask, 'final_score']

    # Sentiment label
    df['sentiment_label'] = df['final_score'].apply(_label_sentiment)

    # Keep textblob_score as alias for backward compatibility with evaluation
    df['textblob_score'] = df['roberta_score']

    return df


# ── Mental health monitoring ─────────────────────────────────────────

def mental_health_flag(df: pd.DataFrame) -> dict:
    """
    Monitor each sender's emotional patterns for wellbeing indicators.

    Checks the last 30 messages per sender for:
    - >70% negative sentiment → "At Risk — Consistently Negative Pattern"
    - >60% sadness/fear emotions → "Emotional Distress Pattern Detected"
    - Worsening trend (negativity increasing over time)
    - Distress keyword presence (English + Tenglish)

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with sentiment and emotion columns

    Returns
    -------
    dict
        {sender: {"status": "green"/"yellow"/"red",
                   "label": str, "details": str}}
    """
    flags = {}

    for sender in df['sender'].unique():
        sender_df = df[df['sender'] == sender].tail(30)

        if sender_df.empty:
            flags[sender] = {
                "status": "green",
                "label": "Positive",
                "details": "Insufficient data"
            }
            continue

        total = len(sender_df)

        # ── Metric 1: Sentiment ratios ──
        negative_count = (sender_df['sentiment_label'] == 'Negative').sum()
        positive_count = (sender_df['sentiment_label'] == 'Positive').sum()
        neg_ratio = negative_count / total if total > 0 else 0
        pos_ratio = positive_count / total if total > 0 else 0

        # ── Metric 2: Distress emotion ratio ──
        distress_ratio = 0.0
        if 'emotion' in sender_df.columns:
            distress_emotions = sender_df['emotion'].isin(['sadness', 'fear'])
            distress_ratio = distress_emotions.sum() / total if total > 0 else 0

        # ── Metric 3: Worsening trend ──
        worsening = False
        if total >= 10 and 'final_score' in sender_df.columns:
            first_half = sender_df.head(total // 2)['final_score'].mean()
            second_half = sender_df.tail(total // 2)['final_score'].mean()
            if second_half < first_half - 0.15:
                worsening = True

        # ── Metric 4: Distress keyword scan ──
        has_distress_keywords = False
        all_text = ' '.join(sender_df['message'].dropna().astype(str).tolist()).lower()
        all_keywords = DISTRESS_KEYWORDS_EN | DISTRESS_KEYWORDS_TE
        found_keywords = [kw for kw in all_keywords if kw in all_text]
        if len(found_keywords) >= 2:
            has_distress_keywords = True

        # ── Determine flag ──
        if neg_ratio > 0.7 or (has_distress_keywords and neg_ratio > 0.5):
            flags[sender] = {
                "status": "red",
                "label": "At Risk",
                "details": (
                    f"Consistently Negative Pattern — {neg_ratio:.0%} negative "
                    f"in last {total} messages"
                    + (f" | Distress keywords found: {', '.join(found_keywords[:3])}"
                       if found_keywords else "")
                )
            }
        elif distress_ratio > 0.6:
            flags[sender] = {
                "status": "red",
                "label": "Emotional Distress",
                "details": (
                    f"Emotional Distress Pattern — {distress_ratio:.0%} "
                    f"sadness/fear in last {total} messages"
                )
            }
        elif worsening and neg_ratio > 0.3:
            flags[sender] = {
                "status": "yellow",
                "label": "Worsening Trend",
                "details": (
                    f"Sentiment declining over recent messages — "
                    f"{neg_ratio:.0%} negative, trend worsening"
                )
            }
        elif neg_ratio > 0.4 or distress_ratio > 0.3:
            flags[sender] = {
                "status": "yellow",
                "label": "Monitor",
                "details": (
                    f"Mixed patterns — {neg_ratio:.0%} negative, "
                    f"{distress_ratio:.0%} distress emotions"
                )
            }
        elif has_distress_keywords:
            flags[sender] = {
                "status": "yellow",
                "label": "Keywords Detected",
                "details": (
                    f"Distress language found: {', '.join(found_keywords[:3])} "
                    f"— but overall tone is {pos_ratio:.0%} positive"
                )
            }
        else:
            flags[sender] = {
                "status": "green",
                "label": "Positive",
                "details": f"Healthy pattern — {pos_ratio:.0%} positive messages"
            }

    return flags
