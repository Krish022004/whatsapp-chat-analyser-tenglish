"""
topics.py — LDA Topic Modelling using Gensim.

Discovers topics in all messages and assigns each
message a dominant topic. Auto-labels topics based on keywords.
Auto-selects number of topics based on corpus size.
"""

import logging
import pandas as pd
from gensim import corpora
from gensim.models import LdaModel

logger = logging.getLogger(__name__)

# Topic auto-labeling rules (expanded)
TOPIC_RULES = {
    "Work & Academic": {"work", "meeting", "project", "deadline", "assignment",
                        "submit", "professor", "class", "exam", "study",
                        "paper", "research", "submission", "review", "chapter",
                        "prof", "submitted", "implementation", "report",
                        "presentation", "lecture", "attendance", "semester",
                        "placement", "internship", "interview", "resume",
                        "lab", "viva", "grade", "marks", "certificate"},
    "Personal & Emotional": {"love", "miss", "feel", "happy", "sad", "friend",
                             "heart", "care", "worry", "anxiety", "stress",
                             "proud", "support", "feeling", "emotional",
                             "health", "sleep", "mental", "relationship",
                             "family", "mom", "dad", "brother", "sister",
                             "grateful", "alone", "hurt", "broken",
                             "confident", "motivated", "depressed"},
    "Planning": {"plan", "tomorrow", "when", "where", "time", "meet",
                 "saturday", "sunday", "today", "tonight", "evening",
                 "morning", "weekend", "register", "registration", "date",
                 "schedule", "confirm", "available", "free", "ready",
                 "arrange", "booking", "trip", "travel"},
    "Casual & Fun": {"haha", "lol", "bro", "dude", "chill", "fun",
                     "movie", "snack", "food", "cafe", "dinner",
                     "celebrate", "party", "cool", "awesome", "amazing",
                     "lunch", "treat", "game", "cricket", "football",
                     "music", "song", "meme", "joke", "comedy",
                     "birthday", "festival", "reunion", "outing"},
    "Technology": {"ai", "bert", "model", "data", "code", "algorithm",
                   "machine", "learning", "nlp", "chatbot", "neural",
                   "network", "filtering", "hackathon", "python",
                   "github", "api", "database", "server", "deploy",
                   "bug", "debug", "software", "hardware", "laptop",
                   "wifi", "internet", "download", "app"},
    "Daily Life": {"hostel", "canteen", "mess", "food", "bus", "auto",
                   "traffic", "parking", "gym", "workout", "coffee",
                   "tea", "shopping", "library", "room", "weather",
                   "rain", "hot", "cold", "power", "electricity"},
}


def _auto_label(topic_words: list) -> str:
    """Auto-label a topic based on its top keywords."""
    word_set = set(w.lower() for w in topic_words)

    best_label = "General Discussion"
    best_overlap = 0

    for label, keywords in TOPIC_RULES.items():
        overlap = len(word_set & keywords)
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = label

    return best_label


def _auto_num_topics(n_docs: int) -> int:
    """Auto-select number of topics based on corpus size."""
    if n_docs < 50:
        return 3
    elif n_docs < 200:
        return 4
    elif n_docs < 500:
        return 5
    elif n_docs < 1000:
        return 6
    else:
        return 7


def extract_topics(df: pd.DataFrame, num_topics: int = None,
                   words_per_topic: int = 8) -> tuple:
    """
    Perform LDA topic modelling on all messages.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'clean_message' column
    num_topics : int or None
        Number of topics to extract. If None, auto-selects based on corpus size.
    words_per_topic : int
        Number of words per topic to display

    Returns
    -------
    tuple
        (topics_list, df_with_topics)
        topics_list: list of dicts with topic_id, label, keywords, weight
        df_with_topics: DataFrame with 'dominant_topic' column added
    """
    # Get clean messages
    messages = df['clean_message'].dropna().tolist()
    # Filter: require at least 3 words and 3+ char tokens
    messages = [msg for msg in messages if isinstance(msg, str) and len(msg.split()) > 2]

    # Auto-select topic count if not specified
    if num_topics is None:
        num_topics = _auto_num_topics(len(messages))

    if len(messages) < num_topics:
        df['dominant_topic'] = 'General Discussion'
        return [], df

    try:
        # Tokenize — filter out very short tokens
        texts = [[w for w in msg.split() if len(w) >= 3] for msg in messages]
        # Remove empty docs after filtering
        texts = [t for t in texts if len(t) >= 2]

        if len(texts) < num_topics:
            df['dominant_topic'] = 'General Discussion'
            return [], df

        # Build dictionary and corpus
        dictionary = corpora.Dictionary(texts)
        # Filter extremes
        dictionary.filter_extremes(no_below=2, no_above=0.85)

        if len(dictionary) < 5:
            df['dominant_topic'] = 'General Discussion'
            return [], df

        corpus = [dictionary.doc2bow(text) for text in texts]

        # Build LDA model with more passes for better convergence
        lda_model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=num_topics,
            random_state=42,
            passes=15,
            alpha='auto',
            eta='auto',
            per_word_topics=True,
        )

        # Extract topic info
        topics_list = []
        seen_labels = set()
        for topic_id in range(num_topics):
            topic_words = lda_model.show_topic(topic_id, topn=words_per_topic)
            keywords = [word for word, _ in topic_words]
            weight = sum(score for _, score in topic_words)
            label = _auto_label(keywords)

            # Avoid duplicate labels
            if label in seen_labels:
                label = f"{label} ({topic_id + 1})"
            seen_labels.add(label)

            topics_list.append({
                'topic_id': topic_id,
                'label': label,
                'keywords': keywords,
                'weight': round(weight, 4),
            })

        # Assign dominant topic to each message
        dominant_topics = []
        for idx, row in df.iterrows():
            msg = str(row.get('clean_message', ''))
            tokens = [w for w in msg.split() if len(w) >= 3]
            if not tokens or len(tokens) < 2:
                dominant_topics.append('General Discussion')
                continue

            try:
                bow = dictionary.doc2bow(tokens)
                topic_dist = lda_model.get_document_topics(bow)
                if topic_dist:
                    best_topic = max(topic_dist, key=lambda x: x[1])
                    topic_id = best_topic[0]
                    if topic_id < len(topics_list):
                        dominant_topics.append(topics_list[topic_id]['label'])
                    else:
                        dominant_topics.append('General Discussion')
                else:
                    dominant_topics.append('General Discussion')
            except Exception:
                dominant_topics.append('General Discussion')

        df['dominant_topic'] = dominant_topics

        return topics_list, df

    except Exception as e:
        logger.error(f"Topic modelling failed: {e}")
        df['dominant_topic'] = 'General Discussion'
        return [], df
