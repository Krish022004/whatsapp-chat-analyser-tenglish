# 💬 Chat Analyser

A Python + Streamlit web application that performs full NLP analysis on WhatsApp chat exports (.txt files). All NLP runs **locally** using Python ML libraries — no external AI APIs required.

## 🔬 Research Context

This project addresses 4 research gaps identified in our literature review of 20 papers on WhatsApp chat analysis:

1. **Tenglish/Code-Mixed Language** — Support for Telugu-English code-mixed text
2. **Pseudo Real-Time Processing** — Batch-by-batch analysis with live progress
3. **Mental Health Monitoring** — Sustained negative pattern detection
4. **Unified Pipeline** — Integrated sentiment, emotion, NER, and topic modelling

## ✨ Features

- **Sentiment Analysis** — Three-layer: TextBlob + Emoji sentiment + Sarcasm detection
- **Emotion Detection** — 6-class using DistilBERT (HuggingFace)
- **Named Entity Recognition** — SpaCy NER for PERSON, GPE, DATE, ORG
- **Topic Modelling** — LDA with Gensim, auto-labelling
- **TF-IDF Keywords** — Per-sender keyword extraction
- **Tenglish Detection** — Code-mixed language identification
- **Mental Health Monitor** — Wellbeing indicators per sender
- **IEEE Evaluation** — Confusion matrices, F1 scores, classification reports
- **11+ Visualizations** — Dark-themed charts with matplotlib/plotly

## 📦 Installation

### Prerequisites
- Python 3.10 or higher

### Setup

```bash
# Clone or navigate to the project directory
cd "Chat Analyser"

# Install dependencies
pip install -r requirements.txt

# Download SpaCy model
python -m spacy download en_core_web_sm

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger'); nltk.download('averaged_perceptron_tagger_eng')"
```

## 🚀 How to Run

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## 📱 How to Export WhatsApp Chat

1. Open a WhatsApp chat (individual or group)
2. Tap the three dots menu (⋮) → **More** → **Export chat**
3. Choose **Without Media**
4. Save/share the `.txt` file
5. Upload it to Chat Analyser

## 📁 Project Structure

```
chat_analyser/
├── app.py              # Main Streamlit application (6 tabs)
├── parser.py           # WhatsApp .txt parser → DataFrame
├── preprocessor.py     # Text cleaning, tokenization, language detection
├── sentiment.py        # Three-layer sentiment + mental health flags
├── emotion.py          # DistilBERT 6-class emotion detection
├── ner.py              # SpaCy NER + TF-IDF keyword extraction
├── topics.py           # Gensim LDA topic modelling
├── stats.py            # 11 matplotlib chart functions
├── summarizer.py       # Natural language summary generator
├── evaluation.py       # IEEE paper evaluation metrics
├── sample_chat.txt     # 80+ message sample WhatsApp chat
├── requirements.txt    # All dependencies
└── README.md           # This file
```

## 📊 Tabs

| Tab | Contents |
|-----|----------|
| Overview | Summary, metrics, message counts, hourly activity, language distribution, benchmark comparison, novelty statement |
| Sentiment | Pie chart, sentiment over time, sarcasm detection, wellbeing monitor |
| Emotions | Emotion distribution, emotion by sender, top joy/anger/sadness messages |
| Topics & NER | LDA topics, topic wordclouds, NER entities, TF-IDF keywords |
| Chat Stats | Wordcloud, emoji chart, message lengths, day/hour activity, raw data |
| Evaluation | Confusion matrices, F1 scores, classification reports (for IEEE paper) |

## 📸 Screenshots

*Screenshots to be added after running the application.*

## 📄 License

This project is for academic/research purposes.

---

Built with ❤️ using Streamlit, HuggingFace Transformers, SpaCy, NLTK, and Gensim.
