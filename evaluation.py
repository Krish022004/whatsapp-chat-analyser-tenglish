"""
evaluation.py — Evaluation Metrics for Chat Analyser.

Generates accuracy, precision, recall, F1-score, and confusion matrices
for sentiment and emotion models using pseudo ground truth from
independent models. Works with ANY uploaded WhatsApp chat.

Sentiment: Twitter RoBERTa (raw, no emoji/sarcasm) as ground truth
           vs our 4-layer pipeline (RoBERTa + Emoji + Tenglish + Sarcasm).
Emotion: j-hartmann/emotion-english-distilroberta-base as ground truth
         vs our bhadresh-savani/distilbert-base-uncased-emotion model.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import logging
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

logger = logging.getLogger(__name__)

# Light theme colors (matching the app's light UI)
BG_COLOR = '#ffffff'
TEXT_COLOR = '#1e293b'
ACCENT = '#3b82f6'
GRID_COLOR = '#e2e8f0'


# ================================================================
# SENTIMENT EVALUATION
# ================================================================

def evaluate_sentiment(df, n_samples=100, random_state=42):
    """
    Evaluate our 4-layer sentiment pipeline using RoBERTa raw predictions
    (without emoji/Tenglish/sarcasm adjustments) as pseudo ground truth.

    This provides a meaningful evaluation by comparing:
    - Ground truth: RoBERTa transformer-only prediction (Layer 1 raw)
    - Our model: Full 4-layer pipeline (RoBERTa + Emoji + Tenglish + Sarcasm)

    This measures how much the additional layers (emoji, Tenglish, sarcasm)
    change predictions vs the base transformer — showing our pipeline's
    value-add for informal chat text.

    Parameters
    ----------
    df : pd.DataFrame
        Fully analysed DataFrame with 'message', 'word_count',
        'roberta_score', and 'sentiment_label' columns.
    n_samples : int
        Number of messages to sample for evaluation.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict or None
        Evaluation results with accuracy, precision, recall, f1,
        confusion_matrix, classification_report, labels, n_samples.
    """
    # Filter eligible messages
    required_cols = {'message', 'word_count', 'sentiment_label', 'roberta_score'}
    if not required_cols.issubset(df.columns):
        return None

    eligible = df[
        (df['word_count'] > 3) &
        df['message'].notna() &
        df['sentiment_label'].notna() &
        df['roberta_score'].notna()
    ].copy()

    if len(eligible) < 10:
        return None

    # Sample
    n = min(n_samples, len(eligible))
    sample = eligible.sample(n=n, random_state=random_state)

    # Ground truth: RoBERTa raw score → label (no emoji/Tenglish/sarcasm)
    def _roberta_label(score):
        if score > 0.15:
            return 'Positive'
        elif score < -0.15:
            return 'Negative'
        else:
            return 'Neutral'

    y_true = sample['roberta_score'].apply(_roberta_label).tolist()

    # Our 4-layer model predictions (includes emoji + Tenglish + sarcasm adjustments)
    y_pred = sample['sentiment_label'].tolist()

    if len(y_true) < 5:
        return None

    # Compute metrics
    labels = sorted(list(set(y_true + y_pred)))

    results = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels),
        'classification_report': classification_report(
            y_true, y_pred, labels=labels, zero_division=0, output_dict=True
        ),
        'y_true': y_true,
        'y_pred': y_pred,
        'labels': labels,
        'n_samples': n,
    }

    return results


# ================================================================
# EMOTION EVALUATION
# ================================================================

def _load_reference_emotion_model():
    """
    Load the reference emotion model (j-hartmann) for evaluation.
    This is a DIFFERENT model from our primary DistilBERT emotion model,
    providing an independent ground truth reference.
    """
    try:
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1

        ref_classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=1,
            device=device,
            truncation=True,
        )
        return ref_classifier
    except Exception as e:
        logger.error(f"Failed to load reference emotion model: {e}")
        return None


def evaluate_emotion(df, n_samples=100, random_state=42):
    """
    Evaluate our DistilBERT emotion model using j-hartmann's
    emotion-english-distilroberta-base as independent pseudo ground truth.

    Samples n_samples messages (word_count > 5), runs the reference model,
    maps labels to a common space, and compares predictions.

    Label mapping (j-hartmann → our space):
        anger → anger, disgust → anger, fear → fear,
        joy → joy, sadness → sadness, surprise → surprise,
        neutral → neutral

    Parameters
    ----------
    df : pd.DataFrame
        Fully analysed DataFrame with 'message', 'word_count',
        and 'emotion' columns.
    n_samples : int
        Number of messages to sample for evaluation.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict or None
        Evaluation results with accuracy, per_class_f1,
        confusion_matrix, classification_report, labels, n_samples.
    """
    if 'emotion' not in df.columns:
        return None

    # Filter eligible messages (only those our model actually classified)
    eligible = df[
        (df['word_count'] > 5) &
        df['message'].notna() &
        (~df['emotion'].isin(['neutral', 'unknown']))
    ].copy()

    if len(eligible) < 10:
        return None

    # Sample
    n = min(n_samples, len(eligible))
    sample = eligible.sample(n=n, random_state=random_state)

    # Load reference model
    ref_classifier = _load_reference_emotion_model()
    if ref_classifier is None:
        return None

    # Run reference model on sampled messages
    messages = [str(msg)[:512] for msg in sample['message'].tolist()]

    try:
        ref_results = ref_classifier(messages, batch_size=16)
    except Exception as e:
        logger.error(f"Reference emotion classification failed: {e}")
        return None

    # Map j-hartmann labels to our label space
    # j-hartmann: anger, disgust, fear, joy, neutral, sadness, surprise
    # Ours: sadness, joy, love, anger, fear, surprise
    label_map = {
        'anger': 'anger',
        'disgust': 'anger',      # closest negative emotion
        'fear': 'fear',
        'joy': 'joy',
        'neutral': 'neutral',
        'sadness': 'sadness',
        'surprise': 'surprise',
    }

    y_true = []
    for result in ref_results:
        try:
            top = result[0] if isinstance(result, list) else result
            raw_label = top['label']
            mapped = label_map.get(raw_label, raw_label)
            y_true.append(mapped)
        except Exception:
            y_true.append('unknown')

    # Our model predictions
    y_pred = sample['emotion'].tolist()

    # Filter out unknown/neutral for cleaner evaluation
    filtered = [
        (t, p) for t, p in zip(y_true, y_pred)
        if t not in ('unknown', 'neutral') and p not in ('unknown', 'neutral')
    ]

    if len(filtered) < 5:
        return None

    y_true_f, y_pred_f = zip(*filtered)
    y_true_f, y_pred_f = list(y_true_f), list(y_pred_f)

    # Compute metrics
    labels = sorted(list(set(y_true_f + y_pred_f)))

    report = classification_report(
        y_true_f, y_pred_f, labels=labels,
        zero_division=0, output_dict=True
    )

    per_class_f1 = {}
    for label in labels:
        if label in report:
            per_class_f1[label] = report[label]['f1-score']

    results = {
        'accuracy': accuracy_score(y_true_f, y_pred_f),
        'per_class_f1': per_class_f1,
        'confusion_matrix': confusion_matrix(y_true_f, y_pred_f, labels=labels),
        'classification_report': report,
        'y_true': y_true_f,
        'y_pred': y_pred_f,
        'labels': labels,
        'n_samples': len(y_true_f),
    }

    return results


# ================================================================
# PLOTTING FUNCTIONS
# ================================================================

def plot_confusion_matrix(cm, labels, title="Confusion Matrix"):
    """Plot a confusion matrix heatmap with light theme."""
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                ax=ax, linewidths=0.5, linecolor=GRID_COLOR,
                cbar_kws={'shrink': 0.8})

    ax.set_title(title, fontsize=16, fontweight='bold', color=TEXT_COLOR, pad=15)
    ax.set_ylabel('Ground Truth', fontsize=12, color=TEXT_COLOR)
    ax.set_xlabel('Our Model Prediction', fontsize=12, color=TEXT_COLOR)
    ax.tick_params(colors=TEXT_COLOR)

    plt.tight_layout()
    return fig


def plot_f1_scores(f1_dict, title="F1 Score per Class"):
    """Plot horizontal bar chart of F1 scores per class."""
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    labels_list = list(f1_dict.keys())
    scores = list(f1_dict.values())

    colors = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6',
              '#ec4899', '#14b8a6', '#f97316']

    bars = ax.barh(labels_list, scores, color=colors[:len(labels_list)],
                   edgecolor='none', height=0.6, zorder=3)

    for bar, val in zip(bars, scores):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', ha='left', va='center', color=TEXT_COLOR,
                fontweight='bold', fontsize=11)

    ax.set_title(title, fontsize=16, fontweight='bold', color=TEXT_COLOR, pad=15)
    ax.set_xlabel('F1 Score', fontsize=12, color=TEXT_COLOR)
    ax.set_xlim(0, 1.15)
    ax.tick_params(colors=TEXT_COLOR)
    ax.grid(axis='x', color=GRID_COLOR, alpha=0.3, zorder=0)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)

    ax.invert_yaxis()
    plt.tight_layout()
    return fig
