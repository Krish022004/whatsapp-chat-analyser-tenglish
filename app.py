"""
app.py — Main Streamlit application for Chat Analyser.

A unified NLP pipeline for WhatsApp chat analysis including sentiment,
emotion, NER, topic modelling, and mental health monitoring.
"""

import os
import sys
import time
import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Chat Analyser",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    /* Light theme overrides */
    .stApp {
        background-color: #f8fafc;
    }

    /* Metric cards */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.08);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e293b;
        margin: 4px 0;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }

    /* Health badges */
    .badge-green { background: #dcfce7; color: #166534; padding: 6px 16px; border-radius: 20px; font-weight: 600; display: inline-block; font-size: 0.85rem; }
    .badge-yellow { background: #fef9c3; color: #854d0e; padding: 6px 16px; border-radius: 20px; font-weight: 600; display: inline-block; font-size: 0.85rem; }
    .badge-red { background: #fee2e2; color: #991b1b; padding: 6px 16px; border-radius: 20px; font-weight: 600; display: inline-block; font-size: 0.85rem; }

    /* Novelty info box */
    .novelty-box {
        background: #f0fdfa;
        border-left: 4px solid #14b8a6;
        border-radius: 8px;
        padding: 20px;
        margin: 16px 0;
        font-size: 0.95rem;
        line-height: 1.6;
        color: #0f766e;
    }

    /* Topic card */
    .topic-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 8px 0;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
    }
    .topic-label { font-size: 1.1rem; font-weight: 600; color: #3b82f6; }
    .topic-words { font-size: 0.9rem; color: #64748b; margin-top: 6px; }

    /* Benchmark table styling */
    .benchmark-up { color: #10b981; font-weight: 600; }
    .benchmark-down { color: #ef4444; font-weight: 600; }

    /* Header gradient */
    .app-header { text-align: center; padding: 10px 0 20px 0; }
    .app-header h1 {
        font-size: 2.5rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 4px;
    }
    .app-header p { color: #64748b; font-size: 1rem; }

    div[data-testid="stExpander"] { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; }
    
    /* WhatsApp Chat UI */
    .chat-container {
        display: flex;
        flex-direction: column;
        gap: 12px;
        padding: 20px;
        background-color: #efeae2;
        border-radius: 12px;
        max-height: 600px;
        overflow-y: auto;
    }
    .chat-bubble {
        max-width: 75%;
        padding: 10px 14px;
        border-radius: 12px;
        position: relative;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        box-shadow: 0 1px 1px rgba(0,0,0,0.1);
    }
    .chat-bubble.left {
        align-self: flex-start;
        background-color: #ffffff;
        border-top-left-radius: 0;
    }
    .chat-bubble.right {
        align-self: flex-end;
        background-color: #d9fdd3;
        border-top-right-radius: 0;
    }
    .chat-sender {
        font-size: 0.8rem;
        font-weight: bold;
        color: #128c7e;
        margin-bottom: 4px;
    }
    .chat-text {
        font-size: 0.95rem;
        color: #111111;
        line-height: 1.4;
    }
    .chat-meta {
        font-size: 0.7rem;
        color: #667781;
        text-align: right;
        margin-top: 4px;
        display: flex;
        justify-content: flex-end;
        gap: 6px;
        align-items: center;
    }
    .chat-tag {
        font-size: 0.65rem;
        padding: 2px 6px;
        border-radius: 8px;
        font-weight: 600;
    }
    .tag-pos { background: #dcfce7; color: #166534; }
    .tag-neu { background: #f1f5f9; color: #475569; }
    .tag-neg { background: #fee2e2; color: #991b1b; }
</style>
""", unsafe_allow_html=True)


# ── Imports ──────────────────────────────────────────────────
from parser import parse_chat
from preprocessor import preprocess
from sentiment import analyze_sentiment, mental_health_flag
from emotion import detect_emotions
from ner import extract_entities, extract_keywords
from topics import extract_topics
from stats import (
    message_count_chart, hourly_activity_chart, day_activity_chart,
    sentiment_pie, emotion_bar, emotion_by_sender, wordcloud_chart,
    emoji_chart, sentiment_over_time, message_length_chart,
    topic_wordclouds,
)
from summarizer import generate_summary
from evaluation import (
    evaluate_sentiment, evaluate_emotion,
    plot_confusion_matrix, plot_f1_scores,
)


# ── Helper Functions ─────────────────────────────────────────

def render_metric_card(label: str, value: str):
    """Render a styled metric card."""
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def render_health_badge(status: str, label: str, details: str):
    """Render a wellbeing badge."""
    badge_class = f"badge-{status}"
    st.markdown(f'<span class="{badge_class}">{label}</span>', unsafe_allow_html=True)
    st.caption(details)


# ── Sidebar ──────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <div style="font-size: 3rem;">💬</div>
        <h2 style="color: #0f172a; font-weight: 800; margin: 0;">Chat Analyser</h2>
        <p style="color: #64748b; font-size: 0.85rem;">WhatsApp NLP Analysis</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # File upload
    uploaded_file = st.file_uploader(
        "📁 Upload WhatsApp Chat (.txt)",
        type=['txt'],
        help="Export your WhatsApp chat as a .txt file and upload it here"
    )

    # Sample chat button
    use_sample = st.button("📋 Use Sample Chat", use_container_width=True)

    st.divider()

    # Analysis button
    analyse_btn = st.button(
        "🔍 Analyse Chat",
        type="primary",
        use_container_width=True,
    )

    st.divider()
    st.caption("Built with ❤️ for IEEE Research")
    st.caption("All NLP runs locally — no external APIs")


# ── Load Chat Data ───────────────────────────────────────────

# Initialize session state
if 'df_analysed' not in st.session_state:
    st.session_state.df_analysed = None
if 'entities' not in st.session_state:
    st.session_state.entities = None
if 'topics' not in st.session_state:
    st.session_state.topics = None
if 'keywords' not in st.session_state:
    st.session_state.keywords = None
if 'health_flags' not in st.session_state:
    st.session_state.health_flags = None
if 'sent_eval' not in st.session_state:
    st.session_state.sent_eval = None
if 'emo_eval' not in st.session_state:
    st.session_state.emo_eval = None
if 'chat_loaded' not in st.session_state:
    st.session_state.chat_loaded = False
if 'raw_text' not in st.session_state:
    st.session_state.raw_text = None

# Load sample chat
if use_sample:
    sample_path = os.path.join(os.path.dirname(__file__), 'sample_chat.txt')
    if os.path.exists(sample_path):
        with open(sample_path, 'r', encoding='utf-8') as f:
            st.session_state.raw_text = f.read()
        st.session_state.chat_loaded = True
        st.rerun()

# Load uploaded file
if uploaded_file is not None:
    st.session_state.raw_text = uploaded_file.read().decode('utf-8', errors='ignore')
    st.session_state.chat_loaded = True


# ── Main Page ────────────────────────────────────────────────

# Header
st.markdown("""
<div class="app-header">
    <h1>💬 Chat Analyser</h1>
    <p>Advanced WhatsApp NLP Analysis • Sentiment • Emotion • Topics • NER</p>
</div>
""", unsafe_allow_html=True)


# ── Run Analysis ─────────────────────────────────────────────

if analyse_btn and st.session_state.raw_text:
    raw_text = st.session_state.raw_text

    # Progress container
    progress_container = st.container()
    with progress_container:
        progress_bar = st.progress(0)
        status_text = st.empty()
        metrics_counter = st.empty()

        # Batch 1: Parsing
        status_text.markdown("⏳ **Parsing messages... (batch 1/4)**")
        progress_bar.progress(5)

        df = parse_chat(raw_text)
        if df.empty:
            st.error("❌ No messages could be parsed. Please check the file format.")
            st.stop()

        total_msgs = len(df)
        metrics_counter.markdown(f"📊 Messages parsed: **{total_msgs}**")
        progress_bar.progress(15)

        # Preprocess
        status_text.markdown("⏳ **Cleaning and preprocessing text... (batch 1/4)**")
        df = preprocess(df)
        progress_bar.progress(25)

        # Date range and sender filters (apply after parsing)
        # Store for filters
        all_senders = sorted(df['sender'].unique().tolist())

        # Batch 2: Sentiment
        status_text.markdown("⏳ **Running 4-layer sentiment analysis (RoBERTa + Emoji + Tenglish + Sarcasm)... (batch 2/5)**")
        progress_bar.progress(30)

        # RoBERTa handles batching internally — process all at once
        df = analyze_sentiment(df)
        progress_bar.progress(50)
        metrics_counter.markdown(
            f"📊 Sentiment analysed: **{total_msgs}/{total_msgs}** messages"
        )

        # Batch 3: Emotions
        status_text.markdown("⏳ **Detecting emotions (DistilBERT)... (batch 3/5)**")
        progress_bar.progress(55)
        df = detect_emotions(df, batch_size=32)
        progress_bar.progress(70)
        metrics_counter.markdown(f"📊 Emotions detected for **{total_msgs}** messages")

        # Batch 4: Entities and Topics
        status_text.markdown("⏳ **Extracting entities (SpaCy NER) and topics (LDA)... (batch 4/5)**")
        progress_bar.progress(75)

        entities = extract_entities(df)
        progress_bar.progress(80)

        keywords = extract_keywords(df)
        progress_bar.progress(85)

        topics_list, df = extract_topics(df)
        progress_bar.progress(90)

        # Mental health flags
        health_flags = mental_health_flag(df)
        progress_bar.progress(92)

        # Batch 5: Evaluation metrics
        status_text.markdown("⏳ **Running evaluation metrics... (batch 5/5)**")
        metrics_counter.markdown("📊 Evaluating sentiment model...")
        sent_eval = evaluate_sentiment(df)
        progress_bar.progress(95)

        metrics_counter.markdown("📊 Evaluating emotion model (loading reference model)...")
        emo_eval = evaluate_emotion(df)
        progress_bar.progress(100)

        # Done
        status_text.markdown("✅ **Analysis complete!**")
        metrics_counter.markdown(
            f"📊 **{total_msgs}** messages fully analysed • "
            f"**{len(all_senders)}** participants • "
            f"**{len(topics_list)}** topics discovered"
        )
        time.sleep(1)

        # Store results
        st.session_state.df_analysed = df
        st.session_state.entities = entities
        st.session_state.topics = topics_list
        st.session_state.keywords = keywords
        st.session_state.health_flags = health_flags
        st.session_state.sent_eval = sent_eval
        st.session_state.emo_eval = emo_eval

        progress_container.empty()
        st.rerun()


# ── Display Results ──────────────────────────────────────────

if st.session_state.df_analysed is not None:
    df = st.session_state.df_analysed
    entities = st.session_state.entities
    topics_list = st.session_state.topics
    keywords = st.session_state.keywords
    health_flags = st.session_state.health_flags

    # Sidebar filters
    with st.sidebar:
        st.markdown("### 🎯 Filters")

        # Date range
        if not df.empty and 'date' in df.columns:
            min_date = df['date'].min().date()
            max_date = df['date'].max().date()
            date_range = st.date_input(
                "📅 Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )
            if isinstance(date_range, tuple) and len(date_range) == 2:
                mask = (df['date'].dt.date >= date_range[0]) & (df['date'].dt.date <= date_range[1])
                df = df[mask]

        # Sender filter
        all_senders = sorted(st.session_state.df_analysed['sender'].unique().tolist())
        selected_senders = st.multiselect(
            "👤 Filter by Sender",
            options=all_senders,
            default=all_senders,
        )
        if selected_senders:
            df = df[df['sender'].isin(selected_senders)]

    if df.empty:
        st.warning("No messages match the current filters.")
        st.stop()

    # ── TABS ─────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Overview", "💭 Sentiment", "🎭 Emotions",
        "🏷️ Topics & NER", "📈 Chat Stats", "📐 Evaluation Metrics"
    ])

    # ── TAB 1: Overview ──────────────────────────────────────
    with tab1:
        # Summary
        summary = generate_summary(df, entities, topics_list)
        st.markdown(summary)

        st.markdown("---")

        # Metric cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            render_metric_card("Total Messages", str(len(df)))
        with col2:
            render_metric_card("Active Members", str(df['sender'].nunique()))
        with col3:
            date_range_str = f"{df['date'].min().strftime('%b %d')} - {df['date'].max().strftime('%b %d')}"
            render_metric_card("Date Range", date_range_str)
        with col4:
            if 'emotion' in df.columns:
                top_emo = df['emotion'].value_counts().drop(
                    ['neutral', 'unknown'], errors='ignore'
                )
                top_emotion = top_emo.index[0] if not top_emo.empty else 'N/A'
            else:
                top_emotion = 'N/A'
            render_metric_card("Top Emotion", top_emotion.title())

        st.markdown("<br>", unsafe_allow_html=True)

        # Charts
        col_left, col_right = st.columns(2)
        with col_left:
            fig = message_count_chart(df)
            st.plotly_chart(fig, use_container_width=True, key="overview_message_count")
        with col_right:
            fig = hourly_activity_chart(df)
            st.plotly_chart(fig, use_container_width=True, key="overview_hourly_activity")

        # Language distribution
        st.markdown("### 🌐 Language Distribution")
        if 'detected_lang' in df.columns:
            lang_map = {'en': 'English', 'te': 'Telugu', 'mixed': 'Tenglish (Code-Mixed)'}
            lang_counts = df['detected_lang'].map(lang_map).value_counts()
            col1, col2, col3 = st.columns(3)
            for i, (lang, count) in enumerate(lang_counts.items()):
                pct = count / len(df) * 100
                with [col1, col2, col3][i % 3]:
                    render_metric_card(lang, f"{count} ({pct:.1f}%)")

        st.markdown("<br>", unsafe_allow_html=True)

        # Benchmark Comparison
        st.markdown("### 📊 How Does Your Chat Compare?")
        st.caption("Your chat vs Literature Benchmark (from reviewed papers)")

        pos_pct = (df['sentiment_label'] == 'Positive').mean() * 100 if 'sentiment_label' in df.columns else 0
        neu_pct = (df['sentiment_label'] == 'Neutral').mean() * 100 if 'sentiment_label' in df.columns else 0
        neg_pct = (df['sentiment_label'] == 'Negative').mean() * 100 if 'sentiment_label' in df.columns else 0
        avg_len = df['word_count'].mean() if 'word_count' in df.columns else 0

        top_emo_str = top_emotion.title() if top_emotion != 'N/A' else 'N/A'

        def arrow(val, bench, higher_is_better=True):
            if higher_is_better:
                return "🟢 ↑" if val > bench else "🔴 ↓" if val < bench else "⚪ ="
            else:
                return "🟢 ↓" if val < bench else "🔴 ↑" if val > bench else "⚪ ="

        benchmark_data = {
            "Metric": ["% Positive msgs", "% Neutral msgs", "% Negative msgs",
                       "Top emotion", "Avg msg length"],
            "Your Chat": [f"{pos_pct:.1f}%", f"{neu_pct:.1f}%", f"{neg_pct:.1f}%",
                          top_emo_str, f"{avg_len:.1f} words"],
            "Benchmark": ["35%", "45%", "20%", "Joy (most common)", "8-12 words"],
            "Status": [
                arrow(pos_pct, 35), arrow(neu_pct, 45),
                arrow(neg_pct, 20, higher_is_better=False),
                "🟢" if top_emo_str.lower() == "joy" else "⚪",
                "🟢" if 8 <= avg_len <= 12 else "⚪",
            ],
        }
        st.dataframe(pd.DataFrame(benchmark_data), use_container_width=True, hide_index=True)
        st.caption("Benchmarks sourced from WhatsApp Chat Analysis literature (XGBoost study, 2023)")

        st.markdown("<br>", unsafe_allow_html=True)

        # Novelty statement
        st.markdown("""
        <div class="novelty-box">
            <strong>🔬 What makes this project novel?</strong><br><br>
            Unlike existing approaches that study NLP chat tasks in isolation,
            <strong>Chat Analyser</strong> presents a unified pipeline integrating
            sentiment analysis, emotion detection, NER, and topic modelling —
            with specific attention to <strong>code-mixed Tanglish text</strong>
            and <strong>mental health monitoring</strong>.<br><br>
            Our <strong>4-layer sentiment pipeline</strong> (Twitter RoBERTa +
            Emoji Sentiment + Tenglish Keyword Boost + Sarcasm Detection)
            directly addresses limitations of traditional TextBlob-based
            approaches for informal chat analysis. This addresses
            4 research gaps identified in our literature review of 20 papers.
        </div>
        """, unsafe_allow_html=True)

    # ── TAB 2: Sentiment ─────────────────────────────────────
    with tab2:
        st.markdown("### 💭 Sentiment Analysis")

        col_left, col_right = st.columns(2)
        with col_left:
            fig = sentiment_pie(df)
            st.plotly_chart(fig, use_container_width=True, key="sentiment_pie_chart")
        with col_right:
            fig = sentiment_over_time(df)
            st.plotly_chart(fig, use_container_width=True, key="sentiment_over_time_chart")

        # Most positive / negative sender
        st.markdown("---")
        col_pos, col_neg = st.columns(2)

        sender_sentiment = df.groupby('sender')['final_score'].mean()

        with col_pos:
            st.markdown("#### 😊 Most Positive Sender")
            if not sender_sentiment.empty:
                most_pos = sender_sentiment.idxmax()
                st.markdown(f"**{most_pos}** — avg score: {sender_sentiment[most_pos]:.3f}")

        with col_neg:
            st.markdown("#### 😔 Most Negative Sender")
            if not sender_sentiment.empty:
                most_neg = sender_sentiment.idxmin()
                st.markdown(f"**{most_neg}** — avg score: {sender_sentiment[most_neg]:.3f}")

        # Sarcasm flagged messages
        st.markdown("---")
        st.markdown("### 🎭 Sarcasm-Flagged Messages")
        if 'is_sarcasm' in df.columns:
            sarcasm_df = df[df['is_sarcasm'] == True][
                ['sender', 'message', 'textblob_score', 'emoji_sentiment']
            ]
            if not sarcasm_df.empty:
                st.dataframe(sarcasm_df, use_container_width=True, hide_index=True)
            else:
                st.info("No messages flagged for potential sarcasm.")

        # Wellbeing Monitor
        st.markdown("---")
        st.markdown("### 🧠 Wellbeing Monitor")
        st.caption("⚠️ This is not a clinical tool. For research purposes only.")

        if health_flags:
            num_cols = min(3, len(health_flags))
            cols = st.columns(num_cols)
            for i, (sender, flag) in enumerate(health_flags.items()):
                with cols[i % num_cols]:
                    st.markdown(f"**{sender}**")
                    render_health_badge(flag['status'], flag['label'], flag['details'])
                    st.markdown("<br>", unsafe_allow_html=True)

    # ── TAB 3: Emotions ──────────────────────────────────────
    with tab3:
        st.markdown("### 🎭 Emotion Analysis")

        col_left, col_right = st.columns(2)
        with col_left:
            fig = emotion_bar(df)
            st.plotly_chart(fig, use_container_width=True, key="emotion_bar_chart")
        with col_right:
            fig = emotion_by_sender(df)
            st.plotly_chart(fig, use_container_width=True, key="emotion_by_sender_chart")

        st.markdown("---")

        # Top messages by emotion
        for emo, title_em in [('joy', '😊 Most Joyful Messages'),
                               ('anger', '😡 Most Angry Messages'),
                               ('sadness', '😢 Most Sad Messages')]:
            with st.expander(title_em):
                if 'emotion' in df.columns and 'emotion_score' in df.columns:
                    emo_df = df[df['emotion'] == emo].nlargest(
                        5, 'emotion_score'
                    )[['sender', 'message', 'emotion_score']]
                    if not emo_df.empty:
                        st.dataframe(emo_df, use_container_width=True, hide_index=True)
                    else:
                        st.info(f"No {emo} messages detected.")

    # ── TAB 4: Topics & NER ──────────────────────────────────
    with tab4:
        st.markdown("### 🏷️ LDA Topic Analysis")

        if topics_list:
            cols = st.columns(min(len(topics_list), 3))
            for i, topic in enumerate(topics_list):
                with cols[i % 3]:
                    st.markdown(f"""
                    <div class="topic-card">
                        <div class="topic-label">📌 {topic['label']}</div>
                        <div class="topic-words">{', '.join(topic['keywords'])}</div>
                    </div>
                    """, unsafe_allow_html=True)

            # Topic wordclouds
            st.markdown("#### Topic Word Clouds")
            topic_figs = topic_wordclouds(topics_list)
            if topic_figs:
                cols = st.columns(min(len(topic_figs), 3))
                for i, fig in enumerate(topic_figs):
                    with cols[i % 3]:
                        st.pyplot(fig)
                        plt.close(fig)
        else:
            st.info("Not enough messages to extract meaningful topics.")

        st.markdown("---")

        # NER
        st.markdown("### 🔍 Named Entity Recognition")
        if entities:
            for ent_type, ent_label in [('PERSON', '👤 People'),
                                         ('GPE', '📍 Places'),
                                         ('DATE', '📅 Dates'),
                                         ('ORG', '🏢 Organizations')]:
                with st.expander(ent_label):
                    ent_list = entities.get(ent_type, [])
                    if ent_list:
                        st.write(', '.join(ent_list))
                    else:
                        st.info(f"No {ent_label.split(' ')[1].lower()} entities found.")

        st.markdown("---")

        # TF-IDF Keywords
        st.markdown("### 🔑 TF-IDF Keywords per Sender")
        if keywords:
            for sender, kw_list in keywords.items():
                with st.expander(f"📝 {sender}"):
                    if kw_list:
                        st.write(', '.join(kw_list))
                    else:
                        st.info("No significant keywords found.")

    # ── TAB 5: Chat Stats ────────────────────────────────────
    with tab5:
        st.markdown("### 📈 Chat Statistics")

        # Wordcloud
        fig = wordcloud_chart(df)
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("---")

        # Row 1
        col1, col2 = st.columns(2)
        with col1:
            fig = emoji_chart(df)
            st.plotly_chart(fig, use_container_width=True, key="stats_emoji_chart")
        with col2:
            fig = message_length_chart(df)
            st.plotly_chart(fig, use_container_width=True, key="stats_message_length")

        # Row 2
        col1, col2 = st.columns(2)
        with col1:
            fig = day_activity_chart(df)
            st.plotly_chart(fig, use_container_width=True, key="stats_day_activity")
        with col2:
            fig = hourly_activity_chart(df)
            st.plotly_chart(fig, use_container_width=True, key="stats_hourly_activity")

        # Chat UI
        st.markdown("---")
        st.markdown("### 📱 Interactive Chat View")
        show_chat = st.toggle("Show Chat Feed", value=False)
        if show_chat:
            import html as html_lib

            st.caption("Showing the filtered messages in WhatsApp style.")
            chat_html = '<div class="chat-container">'
            
            # Determine sender to put on the right
            senders = df['sender'].unique()
            primary_sender = senders[0] if len(senders) > 0 else None
            
            # Limit to last 200 messages to prevent browser lag
            display_df = df.tail(200)
            
            for _, row in display_df.iterrows():
                is_right = (row['sender'] == primary_sender)
                align_class = 'right' if is_right else 'left'
                
                # Sentiment tag
                sent = row.get('sentiment_label', 'Neutral')
                if sent == 'Positive': tag_class = 'tag-pos'
                elif sent == 'Negative': tag_class = 'tag-neg'
                else: tag_class = 'tag-neu'
                
                emo = row.get('emotion', '').title()
                emo_text = f" • {emo}" if emo and emo not in ['Neutral', 'Unknown'] else ""
                
                # Escape HTML in message text and sender name to prevent layout breaks
                safe_message = html_lib.escape(str(row["message"]))
                safe_sender = html_lib.escape(str(row["sender"]))
                safe_sent = html_lib.escape(str(sent))
                safe_emo = html_lib.escape(str(emo_text))
                
                sender_html = "" if is_right else f'<div class="chat-sender">{safe_sender}</div>'
                
                chat_html += f'''
                <div class="chat-bubble {align_class}">
                    {sender_html}
                    <div class="chat-text">{safe_message}</div>
                    <div class="chat-meta">
                        <span class="chat-tag {tag_class}">{safe_sent}{safe_emo}</span>
                        <span>{row["date"].strftime("%H:%M")}</span>
                    </div>
                </div>
                '''
            chat_html += '</div>'
            st.markdown(chat_html, unsafe_allow_html=True)

        # Raw data table
        st.markdown("---")
        show_raw = st.toggle("📋 Show Raw Data Table", value=False)
        if show_raw:
            display_cols = ['date', 'time', 'sender', 'message', 'word_count',
                            'sentiment_label', 'final_score', 'emotion',
                            'dominant_topic', 'detected_lang']
            available_cols = [c for c in display_cols if c in df.columns]
            st.dataframe(df[available_cols], use_container_width=True, hide_index=True)

    # ── TAB 6: Evaluation Metrics ────────────────────────────
    with tab6:
        st.markdown("### 📐 Evaluation Metrics")
        st.caption("For IEEE paper — Model Performance Analysis")

        # Read stored evaluation results
        sent_eval = st.session_state.sent_eval
        emo_eval = st.session_state.emo_eval

        # ── Sentiment Evaluation ─────────────────────────────
        st.markdown("#### 💭 Sentiment Model Evaluation")
        st.caption(
            "Ground truth: RoBERTa raw prediction (Layer 1 only)  |  "
            "Our model: 4-layer (RoBERTa + Emoji + Tenglish + Sarcasm)  |  "
            f"Sample: {sent_eval['n_samples']} messages" if sent_eval else ""
        )

        if sent_eval:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                render_metric_card("Accuracy", f"{sent_eval['accuracy']:.3f}")
            with col2:
                render_metric_card("Precision", f"{sent_eval['precision']:.3f}")
            with col3:
                render_metric_card("Recall", f"{sent_eval['recall']:.3f}")
            with col4:
                render_metric_card("F1-Score", f"{sent_eval['f1']:.3f}")

            st.markdown("<br>", unsafe_allow_html=True)

            col_cm, col_f1 = st.columns(2)
            with col_cm:
                fig = plot_confusion_matrix(
                    sent_eval['confusion_matrix'],
                    sent_eval['labels'],
                    "Sentiment Confusion Matrix"
                )
                st.pyplot(fig)
                plt.close(fig)

            with col_f1:
                report = sent_eval['classification_report']
                f1_dict = {}
                for label in sent_eval['labels']:
                    if label in report:
                        f1_dict[label] = report[label]['f1-score']
                if f1_dict:
                    fig = plot_f1_scores(f1_dict, "Sentiment F1 per Class")
                    st.pyplot(fig)
                    plt.close(fig)

            with st.expander("📋 Full Sentiment Classification Report"):
                report_df = pd.DataFrame(sent_eval['classification_report']).T
                st.dataframe(report_df, use_container_width=True)
        else:
            st.info("Not enough eligible messages (word_count > 3) for sentiment evaluation.")

        st.markdown("---")

        # ── Emotion Evaluation ───────────────────────────────
        st.markdown("#### 🎭 Emotion Model Evaluation")
        st.caption(
            "Ground truth: j-hartmann/distilroberta-base  |  "
            "Our model: bhadresh-savani/distilbert-base  |  "
            f"Sample: {emo_eval['n_samples']} messages" if emo_eval else ""
        )

        if emo_eval:
            col1, col2, col3 = st.columns(3)
            with col1:
                render_metric_card("Accuracy", f"{emo_eval['accuracy']:.3f}")
            with col2:
                if emo_eval['per_class_f1']:
                    avg_f1 = sum(emo_eval['per_class_f1'].values()) / len(emo_eval['per_class_f1'])
                    render_metric_card("Avg F1-Score", f"{avg_f1:.3f}")
            with col3:
                render_metric_card("Classes", str(len(emo_eval['labels'])))

            st.markdown("<br>", unsafe_allow_html=True)

            col_cm, col_f1 = st.columns(2)
            with col_cm:
                fig = plot_confusion_matrix(
                    emo_eval['confusion_matrix'],
                    emo_eval['labels'],
                    "Emotion Confusion Matrix"
                )
                st.pyplot(fig)
                plt.close(fig)

            with col_f1:
                if emo_eval['per_class_f1']:
                    fig = plot_f1_scores(emo_eval['per_class_f1'],
                                         "Emotion F1 per Class")
                    st.pyplot(fig)
                    plt.close(fig)

            with st.expander("📋 Full Emotion Classification Report"):
                report_df = pd.DataFrame(emo_eval['classification_report']).T
                st.dataframe(report_df, use_container_width=True)
        else:
            st.info("Not enough eligible messages (word_count > 5) for emotion evaluation.")

else:
    # Welcome screen when no analysis has been run
    st.markdown("""
    <div style="text-align: center; padding: 60px 20px;">
        <div style="font-size: 5rem; margin-bottom: 20px;">📱💬</div>
        <h2 style="color: #475569; font-weight: 500;">
            Upload a WhatsApp chat export or use the sample chat
        </h2>
        <p style="color: #64748b; font-size: 1rem; max-width: 500px; margin: 20px auto;">
            Upload a .txt file exported from WhatsApp, then click
            <strong>🔍 Analyse Chat</strong> to run the full NLP pipeline.
        </p>
        <div style="margin-top: 30px; padding: 20px; background: #ffffff;
            border-radius: 12px; max-width: 400px; margin-left: auto;
            margin-right: auto; border: 1px solid #e2e8f0; box-shadow: 0 4px 6px rgba(0,0,0,0.05);">
            <p style="color: #3b82f6; font-weight: 600; margin-bottom: 8px;">
                ✨ Features
            </p>
            <p style="color: #64748b; font-size: 0.9rem; line-height: 1.8;">
                Sentiment Analysis • Emotion Detection<br>
                Named Entity Recognition • Topic Modelling<br>
                Tenglish Support • Mental Health Monitor<br>
                IEEE Evaluation Metrics
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)
