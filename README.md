# Roblox App Review Sentiment Analysis

Sentiment analysis of Roblox user reviews from the Google Play Store using self-scraped data, lexicon-based sentiment labeling, and deep learning (Bidirectional LSTM/GRU) with three experimental configurations.

## Background

This project implements an end-to-end sentiment analysis pipeline, starting from independent data collection through web scraping, followed by automatic lexicon-based sentiment labeling in Indonesian, and finally training and comparing multiple deep learning architectures to classify Roblox user reviews into three sentiment categories: **Positive**, **Neutral**, and **Negative**.

## Dataset

- **Source:** Self-scraped from the Google Play Store using the `google-play-scraper` library
- **Target App:** Roblox (`com.roblox.client`)
- **Total Reviews:** 10,100 Indonesian-language reviews (sorted by relevance)
- **Features:** `content` (review text), `score` (rating from 1–5)

### Sentiment Distribution (Lexicon-Based Labeling)

| Sentiment | Count | Percentage |
| ---------- | ----: | ---------: |
| Positive   | 6,409 |      ~63.5% |
| Neutral    | 1,862 |      ~18.4% |
| Negative   | 1,829 |      ~18.1% |

---

## Methodology / Pipeline

```text
Google Play Store
   │
   ├─► Data Scraping (google-play-scraper)
   │     └─ 10,100 Roblox reviews → roblox_reviews.csv
   │
   ├─► Text Preprocessing
   │     ├─ Cleaning (remove symbols, numbers, punctuation)
   │     ├─ Case folding
   │     ├─ Tokenization
   │     ├─ Stopword removal (NLTK + Sastrawi)
   │     └─ Stemming (Sastrawi Stemmer)
   │
   ├─► Sentiment Labeling
   │     └─ Lexicon-based sentiment labeling
   │         → Positive / Neutral / Negative
   │
   ├─► Feature Extraction
   │     ├─ Tokenizer (vocabulary size = 20,000)
   │     ├─ Sequence padding (maxlen = 100)
   │     └─ Label encoding + One-hot encoding (3 classes)
   │
   ├─► Model Training (3 Experimental Configurations)
   │     ├─ Configuration 1: Bidirectional LSTM (80/20 split)
   │     ├─ Configuration 2: Bidirectional GRU (80/20 split)
   │     └─ Configuration 3: Bidirectional GRU (70/30 split) ← Best Model
   │
   └─► Model Selection & Export
         └─ Configuration 3 selected → model_gru_70_30.h5
```

---

## Tools & Tech Stack

- **Programming Language:** Python
- **Data Collection:** `google-play-scraper`
- **NLP Preprocessing:** NLTK, Sastrawi (Indonesian stemming & stopword removal)
- **Deep Learning:** TensorFlow / Keras (Embedding, Bidirectional LSTM, Bidirectional GRU)
- **Visualization:** Matplotlib, Seaborn, WordCloud
- **Model Persistence:** Pickle (Tokenizer & Label Encoder), HDF5 (Trained Model)

---

## Experimental Results

| Configuration | Architecture | Train/Test Split | Test Accuracy | Weighted F1 |
| ------------- | ------------ | ---------------- | ------------: | ----------: |
| 1 | Bi-LSTM (64) + Dense (64) | 80/20 | 94.41% | 0.94 |
| 2 | Bi-GRU (64) + Dense (64) | 80/20 | 94.85% | 0.95 |
| **3** | **Bi-GRU (64) + Dense (64)** | **70/30** | **94.98%** ✅ | **0.95** |

**Selected Model:** Configuration 3 (Bidirectional GRU, 70/30 split), achieving the highest test accuracy among all experiments and surpassing the predefined performance target of 85%.

### Classification Report (Best Model)

| Class | Precision | Recall | F1-Score | Support |
| ------ | --------: | -----: | -------: | ------: |
| Negative | 0.97 | 0.89 | 0.93 | 549 |
| Neutral | 0.84 | 0.92 | 0.88 | 558 |
| Positive | 0.98 | 0.97 | 0.98 | 1,923 |
| **Overall Accuracy** | | | **0.95** | 3,030 |

The model achieved excellent performance in identifying **Positive** (F1 = 0.98) and **Negative** (F1 = 0.93) reviews. The **Neutral** class was comparatively more challenging (F1 = 0.88), which is expected due to the inherently ambiguous nature of neutral sentiment.

---

## Visualizations

### Sentiment Distribution

<img src="images/01_sentiment_distribution_pie.png" alt="Sentiment Distribution" width="400"/>

### Word Cloud

<img src="images/02_wordcloud.png" alt="Word Cloud" width="400"/>

---

## Repository Structure

```text
roblox-sentiment-analysis/
├── README.md
├── notebooks/
│   ├── 01_data_scraping.ipynb
│   └── 02_sentiment_analysis.ipynb
├── images/
│   ├── 01_sentiment_distribution_pie.png
│   └── 02_wordcloud.png
├── data/
│   └── roblox_reviews.csv
├── models/
│   ├── model_gru_70_30.h5
│   ├── tokenizer.pkl
│   └── label_encoder.pkl
└── requirements.txt
```

---

## How to Run

```bash
pip install -r requirements.txt

# 1. Scrape review data (skip if roblox_reviews.csv already exists)
jupyter notebook notebooks/01_data_scraping.ipynb

# 2. Perform preprocessing, sentiment labeling,
#    model training, and evaluation
jupyter notebook notebooks/02_sentiment_analysis.ipynb
```

### Load the Trained Model for Inference

```python
import pickle
import tensorflow as tf

model = tf.keras.models.load_model("models/model_gru_70_30.h5")

with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("models/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# Use the predict_sentiment() function from the notebook
# to classify new review texts.
```

---

## Notes

- This project was completed as part of the **Asah Independent Study Program by Dicoding (MBKM)**.
- All review data were **100% self-scraped**.
- Sentiment labels were generated using an **Indonesian lexicon-based approach** instead of manual annotation or pre-trained sentiment models.
- Three experimental configurations (Bi-LSTM vs. Bi-GRU and different train/test splits) were evaluated to objectively identify the best-performing model before deployment.