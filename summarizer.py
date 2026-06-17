"""
summarizer.py — Auto-generate a natural language chat summary.
"""

import pandas as pd


def generate_summary(df: pd.DataFrame, entities: dict = None,
                     topics: list = None) -> str:
    """
    Generate a natural language summary of the chat.

    Parameters
    ----------
    df : pd.DataFrame
        Fully analyzed DataFrame with all columns
    entities : dict
        NER entities dict (PERSON, GPE, DATE, ORG)
    topics : list
        LDA topics list

    Returns
    -------
    str
        Multi-line summary paragraph
    """
    if df.empty:
        return "No messages found in the chat."

    total_messages = len(df)
    senders = df['sender'].unique().tolist()
    num_senders = len(senders)
    sender_list = ', '.join(senders[:-1]) + f' and {senders[-1]}' if len(senders) > 1 else senders[0]

    start_date = df['date'].min().strftime('%B %d, %Y')
    end_date = df['date'].max().strftime('%B %d, %Y')

    top_sender = df['sender'].value_counts().index[0]
    top_sender_count = df['sender'].value_counts().values[0]

    # Sentiment stats
    sentiment_summary = 'Neutral'
    pos_pct = 0
    if 'sentiment_label' in df.columns:
        sent_counts = df['sentiment_label'].value_counts(normalize=True) * 100
        pos_pct = sent_counts.get('Positive', 0)
        neg_pct = sent_counts.get('Negative', 0)
        if pos_pct > neg_pct:
            sentiment_summary = 'Positive'
        elif neg_pct > pos_pct:
            sentiment_summary = 'Negative'

    # Dominant emotion
    dominant_emotion = 'unknown'
    if 'emotion' in df.columns:
        emotion_counts = df['emotion'].value_counts()
        # Exclude neutral and unknown
        real_emotions = emotion_counts.drop(['neutral', 'unknown'], errors='ignore')
        if not real_emotions.empty:
            dominant_emotion = real_emotions.index[0]

    # Topic labels
    topic_labels = []
    if topics:
        topic_labels = list(set(t['label'] for t in topics))

    # Entities
    persons = entities.get('PERSON', []) if entities else []
    places = entities.get('GPE', []) if entities else []

    # Sarcasm count
    sarcasm_count = 0
    if 'is_sarcasm' in df.columns:
        sarcasm_count = df['is_sarcasm'].sum()

    # Build summary
    lines = []
    lines.append(
        f"This chat contains **{total_messages} messages** exchanged between "
        f"**{num_senders} participants**: {sender_list}."
    )
    lines.append(
        f"The conversation spans from **{start_date}** to **{end_date}**."
    )
    lines.append(
        f"The most active participant is **{top_sender}** with "
        f"**{top_sender_count} messages**."
    )
    lines.append(
        f"Overall sentiment is **{sentiment_summary}** "
        f"({pos_pct:.1f}% positive messages)."
    )
    lines.append(
        f"The dominant emotion expressed is **{dominant_emotion}**."
    )

    if topic_labels:
        lines.append(f"Top topics discussed: **{', '.join(topic_labels)}**.")

    if persons:
        lines.append(f"People mentioned: {', '.join(persons[:5])}.")

    if places:
        lines.append(f"Places mentioned: {', '.join(places[:5])}.")

    if sarcasm_count > 0:
        lines.append(
            f"**{sarcasm_count} messages** were flagged for possible sarcasm."
        )

    return '\n\n'.join(lines)
