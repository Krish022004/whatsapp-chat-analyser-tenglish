"""
stats.py — Generate all charts as plotly/matplotlib figures.

Most charts use Plotly for interactive Light Mode visualization.
Wordclouds use Matplotlib since Plotly doesn't natively support them.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wordcloud import WordCloud
from collections import Counter
import plotly.express as px
import plotly.graph_objects as go

# Light theme colors
BG_COLOR = '#ffffff'
TEXT_COLOR = '#333333'
ACCENT = '#3b82f6'  # Blue

PALETTE = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6',
           '#ec4899', '#14b8a6', '#f97316', '#6366f1', '#84cc16']

SENTIMENT_COLORS = {'Positive': '#10b981', 'Neutral': '#94a3b8', 'Negative': '#ef4444'}
EMOTION_COLORS = {
    'joy': '#10b981', 'sadness': '#3b82f6', 'anger': '#ef4444',
    'fear': '#8b5cf6', 'surprise': '#f59e0b', 'love': '#ec4899',
    'neutral': '#94a3b8', 'unknown': '#64748b', 'disgust': '#d946ef',
}

def _apply_light_layout(fig, title):
    """Apply clean light mode template to Plotly figures."""
    fig.update_layout(
        title={'text': title, 'font': {'size': 20, 'family': 'Inter, sans-serif'}},
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=TEXT_COLOR, family='Inter, sans-serif'),
        margin=dict(t=60, b=40, l=40, r=20),
        xaxis=dict(showgrid=True, gridcolor='#e2e8f0', zeroline=False),
        yaxis=dict(showgrid=True, gridcolor='#e2e8f0', zeroline=False),
    )
    return fig


def message_count_chart(df: pd.DataFrame):
    """Bar chart — messages per sender using Plotly."""
    counts = df['sender'].value_counts().reset_index()
    counts.columns = ['Sender', 'Message Count']
    
    fig = px.bar(
        counts, x='Sender', y='Message Count',
        text='Message Count',
        color='Sender',
        color_discrete_sequence=PALETTE
    )
    fig.update_traces(textposition='outside', marker_line_width=0)
    fig.update_layout(showlegend=False)
    return _apply_light_layout(fig, 'Messages Per Sender')


def hourly_activity_chart(df: pd.DataFrame):
    """Line chart — messages by hour of day using Plotly."""
    hourly = df.groupby('hour').size().reset_index(name='Message Count')
    
    # Ensure all 24 hours exist
    all_hours = pd.DataFrame({'hour': range(24)})
    hourly = all_hours.merge(hourly, on='hour', how='left').fillna(0)
    
    fig = px.area(
        hourly, x='hour', y='Message Count',
        markers=True,
    )
    fig.update_traces(line_color=ACCENT, fillcolor='rgba(59, 130, 246, 0.2)')
    
    fig.update_layout(
        xaxis_title='Hour of Day',
        xaxis=dict(tickmode='linear', dtick=2)
    )
    return _apply_light_layout(fig, 'Hourly Activity Pattern')


def day_activity_chart(df: pd.DataFrame):
    """Bar chart — messages by day of week using Plotly."""
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_counts = df['day_of_week'].value_counts().reindex(day_order, fill_value=0).reset_index()
    day_counts.columns = ['Day', 'Message Count']
    
    fig = px.bar(
        day_counts, x='Day', y='Message Count',
        text='Message Count',
        color_discrete_sequence=[ACCENT]
    )
    fig.update_traces(textposition='outside', marker_line_width=0)
    return _apply_light_layout(fig, 'Activity by Day of Week')


def sentiment_pie(df: pd.DataFrame):
    """Donut chart — Positive/Negative/Neutral distribution."""
    counts = df['sentiment_label'].value_counts().reset_index()
    counts.columns = ['Sentiment', 'Count']
    
    fig = px.pie(
        counts, names='Sentiment', values='Count',
        color='Sentiment', color_discrete_map=SENTIMENT_COLORS,
        hole=0.5
    )
    fig.update_traces(textposition='inside', textinfo='percent+label', 
                      hoverinfo='label+percent+value',
                      marker=dict(line=dict(color='#ffffff', width=2)))
    
    fig.update_layout(showlegend=False)
    return _apply_light_layout(fig, 'Sentiment Distribution')


def emotion_bar(df: pd.DataFrame):
    """Bar chart — emotion distribution counts."""
    if 'emotion' not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No emotion data available", showarrow=False, font=dict(size=16))
        return _apply_light_layout(fig, 'Emotion Distribution')

    counts = df['emotion'].value_counts().reset_index()
    counts.columns = ['Emotion', 'Count']
    
    fig = px.bar(
        counts, x='Emotion', y='Count',
        text='Count', color='Emotion',
        color_discrete_map=EMOTION_COLORS
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(showlegend=False)
    return _apply_light_layout(fig, 'Emotion Distribution')


def emotion_by_sender(df: pd.DataFrame):
    """Grouped bar chart — emotion per sender."""
    if 'emotion' not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No emotion data available", showarrow=False, font=dict(size=16))
        return _apply_light_layout(fig, 'Emotion Distribution by Sender')

    pivot = df.groupby(['sender', 'emotion']).size().reset_index(name='Count')
    
    fig = px.bar(
        pivot, x='sender', y='Count', color='emotion',
        barmode='group', color_discrete_map=EMOTION_COLORS
    )
    fig.update_layout(xaxis_title='', legend_title_text='Emotion')
    return _apply_light_layout(fig, 'Emotion Distribution by Sender')


def emoji_chart(df: pd.DataFrame):
    """Horizontal bar chart — top 10 emojis."""
    import emoji as emoji_lib

    all_emojis = []
    for emoji_list in df['emojis']:
        if isinstance(emoji_list, list):
            all_emojis.extend(emoji_list)

    if not all_emojis:
        fig = go.Figure()
        fig.add_annotation(text="No emojis found", showarrow=False, font=dict(size=16))
        return _apply_light_layout(fig, 'Top 10 Emojis')

    counter = Counter(all_emojis).most_common(10)
    emojis_list = [e for e, _ in counter]
    counts = [c for _, c in counter]

    emoji_names = []
    for em in emojis_list:
        try:
            name = emoji_lib.demojize(em).strip(':').replace('_', ' ').title()
            # Combine emoji char with name for nice display
            emoji_names.append(f"{em} {name}")
        except Exception:
            emoji_names.append(em)

    df_emoji = pd.DataFrame({'Emoji': emoji_names, 'Count': counts})
    df_emoji = df_emoji.sort_values(by='Count', ascending=True)  # Plotly horizontal bars sort from bottom up
    
    fig = px.bar(
        df_emoji, x='Count', y='Emoji', orientation='h',
        text='Count', color_discrete_sequence=[ACCENT]
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(yaxis_title='')
    return _apply_light_layout(fig, 'Top 10 Emojis')


def sentiment_over_time(df: pd.DataFrame):
    """Line chart — average sentiment by date."""
    daily = df.groupby(df['date'].dt.date)['final_score'].mean().reset_index()
    daily.columns = ['Date', 'Average Sentiment Score']
    
    if daily.empty:
        fig = go.Figure()
        fig.add_annotation(text="No sentiment data", showarrow=False, font=dict(size=16))
        return _apply_light_layout(fig, 'Sentiment Over Time')

    fig = px.line(
        daily, x='Date', y='Average Sentiment Score',
        markers=True
    )
    fig.update_traces(line_color=ACCENT, marker=dict(size=8))
    fig.add_hline(y=0, line_dash="dash", line_color="#cbd5e1")
    
    return _apply_light_layout(fig, 'Sentiment Over Time')


def message_length_chart(df: pd.DataFrame):
    """Bar chart — average word count per sender."""
    avg_length = df.groupby('sender')['word_count'].mean().sort_values(ascending=False).reset_index()
    avg_length.columns = ['Sender', 'Avg Word Count']
    
    fig = px.bar(
        avg_length, x='Sender', y='Avg Word Count',
        text=avg_length['Avg Word Count'].apply(lambda x: f'{x:.1f}'),
        color='Sender', color_discrete_sequence=PALETTE
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(showlegend=False)
    return _apply_light_layout(fig, 'Average Message Length by Sender')


# --- Matplotlib Fallbacks for WordClouds ---

def wordcloud_chart(df: pd.DataFrame):
    """WordCloud of all clean messages (Matplotlib)."""
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    text = ' '.join(df['clean_message'].dropna().astype(str).tolist())
    if not text.strip():
        ax.text(0.5, 0.5, 'No text data for wordcloud', ha='center', va='center',
                color=TEXT_COLOR, fontsize=14, transform=ax.transAxes)
        ax.axis('off')
        return fig

    wc = WordCloud(
        width=1400, height=700,
        background_color=BG_COLOR,
        colormap='viridis',
        max_words=100,
        max_font_size=120,
        random_state=42,
        collocations=False,
    ).generate(text)

    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title('Word Cloud', fontsize=18, fontweight='bold',
                 color=TEXT_COLOR, pad=15)
    plt.tight_layout()
    return fig


def topic_wordclouds(topics: list):
    """Generate one wordcloud per LDA topic. Returns list of figures (Matplotlib)."""
    figs = []

    for topic in topics:
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor(BG_COLOR)
        ax.set_facecolor(BG_COLOR)

        words = ' '.join(topic['keywords'])
        if not words.strip():
            continue

        wc = WordCloud(
            width=800, height=400,
            background_color=BG_COLOR,
            colormap='viridis',
            max_words=20,
            random_state=42,
        ).generate(words)

        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(f"Topic: {topic['label']}",
                     fontsize=14, fontweight='bold', color=TEXT_COLOR, pad=10)
        plt.tight_layout()
        figs.append(fig)

    return figs
