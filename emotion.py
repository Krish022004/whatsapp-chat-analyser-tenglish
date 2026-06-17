"""
emotion.py — 6-class emotion detection using HuggingFace DistilBERT.

Model: bhadresh-savani/distilbert-base-uncased-emotion
Emotions: joy, sadness, anger, fear, surprise, disgust
"""

import streamlit as st
import pandas as pd
import logging

logger = logging.getLogger(__name__)

# Emotion labels from the model
EMOTION_LABELS = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']


@st.cache_resource
def load_emotion_model():
    """Load the emotion classification pipeline. Cached across reruns."""
    try:
        import torch
        from transformers import pipeline

        # Auto-detect GPU
        if torch.cuda.is_available():
            device = 0  # Use first GPU
            logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = -1  # CPU fallback
            logger.info("CUDA not available, using CPU")

        classifier = pipeline(
            "text-classification",
            model="bhadresh-savani/distilbert-base-uncased-emotion",
            top_k=1,
            device=device,
            truncation=True,
        )
        return classifier
    except Exception as e:
        logger.error(f"Failed to load emotion model: {e}")
        return None


def detect_emotions(df: pd.DataFrame, batch_size: int = 32) -> pd.DataFrame:
    """
    Run 6-class emotion detection on messages.

    - Only processes messages with word_count > 5
    - Shorter messages are assigned emotion = "neutral"
    - Processes in batches for speed

    Adds columns:
    - emotion: predicted emotion label
    - emotion_score: confidence score

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed DataFrame with 'message' and 'word_count' columns
    batch_size : int
        Number of messages to process per batch

    Returns
    -------
    pd.DataFrame
        DataFrame with emotion and emotion_score columns
    """
    if df.empty:
        df['emotion'] = 'unknown'
        df['emotion_score'] = 0.0
        return df

    # Initialize columns
    df['emotion'] = 'neutral'
    df['emotion_score'] = 0.0

    # Get messages that are long enough for classification
    mask = df['word_count'] > 5
    long_msgs = df.loc[mask, 'message'].tolist()
    long_indices = df.loc[mask].index.tolist()

    if not long_msgs:
        return df

    # Load model
    classifier = load_emotion_model()
    if classifier is None:
        df.loc[mask, 'emotion'] = 'unknown'
        return df

    # Truncate very long messages
    clean_msgs = [msg[:512] if isinstance(msg, str) else str(msg)[:512] for msg in long_msgs]

    # Use Dataset wrapper for efficient GPU batching (avoids sequential warning)
    try:
        from transformers.pipelines.pt_utils import KeyDataset
        from datasets import Dataset as HFDataset

        dataset = HFDataset.from_dict({"text": clean_msgs})
        all_results = []
        for result in classifier(KeyDataset(dataset, "text"), batch_size=batch_size):
            all_results.append(result)
    except ImportError:
        # Fallback: pass full list at once (still batched internally)
        try:
            all_results = classifier(clean_msgs, batch_size=batch_size)
        except Exception as e:
            logger.warning(f"Emotion classification failed: {e}")
            all_results = [None] * len(clean_msgs)
    except Exception as e:
        logger.warning(f"Emotion Dataset pipeline failed, using fallback: {e}")
        try:
            all_results = classifier(clean_msgs, batch_size=batch_size)
        except Exception:
            all_results = [None] * len(clean_msgs)

    # Map results back to DataFrame
    for idx, result in zip(long_indices, all_results):
        try:
            if result is not None and len(result) > 0:
                top = result[0] if isinstance(result, list) else result
                df.at[idx, 'emotion'] = top['label']
                df.at[idx, 'emotion_score'] = round(top['score'], 4)
        except Exception as e:
            logger.warning(f"Failed to process emotion result at index {idx}: {e}")
            df.at[idx, 'emotion'] = 'unknown'
            df.at[idx, 'emotion_score'] = 0.0

    return df
