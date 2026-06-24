# Tweet Sentiment / Emotion Analysis

> Classify the **emotion** expressed in a tweet using classical Machine Learning and Deep Learning models.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Setup & Installation](#setup--installation)
5. [How to Run](#how-to-run)
6. [Models Implemented](#models-implemented)
7. [Results](#results)
8. [Technologies Used](#technologies-used)
9. [License](#license)

---

## Project Overview

Social media platforms like Twitter generate massive amounts of text data every second. Understanding the **emotion** behind a tweet is a valuable Natural Language Processing (NLP) task with applications in brand monitoring, mental health detection, and public sentiment tracking.

This project builds and compares **6 machine learning models** — from classical baselines to deep learning — to automatically detect the emotion in a tweet.

**Emotions detected:**
`anger`, `boredom`, `empty`, `enthusiasm`, `fun`, `happiness`, `hate`, `love`, `neutral`, `relief`, `sadness`, `surprise`, `worry`

---

## Dataset

| Property | Value |
|----------|-------|
| Source | Public Domain (CC0) |
| File | `Sentiment_Analysis.csv` |
| Total Rows | 40,000 tweets |
| Features used | `content` (tweet text) |
| Target | `sentiment` (13 emotion classes) |

**Columns:**
- `tweet_id` — Unique ID (ignored)
- `sentiment` — Emotion label (target)
- `author` — Twitter username (ignored)
- `content` — Raw tweet text (used for training)

---

## Project Structure

```
sentiment_analysis/
│
├── Sentiment_Analysis.csv       # Dataset
├── Sentiment_Analysis.ipynb     # Main notebook (all phases)
├── requirements.txt             # Python dependencies
└── README.md                    # This file

Generated after running the notebook:
├── class_distribution.png       # Bar + pie chart of class counts
├── tweet_lengths.png            # Tweet length distribution
├── model_comparison.png         # Final accuracy comparison chart
├── Logistic_Regression_cm.png   # Confusion matrix – LR
├── K-Nearest_Neighbors_cm.png   # Confusion matrix – KNN
├── Decision_Tree_cm.png         # Confusion matrix – DT
├── ANN_cm.png                   # Confusion matrix – ANN
├── CNN_cm.png                   # Confusion matrix – CNN
├── LSTM_(RNN)_cm.png            # Confusion matrix – LSTM
├── ANN_history.png              # ANN training curve
├── CNN_history.png              # CNN training curve
└── LSTM_history.png             # LSTM training curve
```

---

## Setup & Installation

### Prerequisites
- Python 3.8 or higher
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow keras
```

---

## How to Run

1. **Clone / download the project** and place `Sentiment_Analysis.csv` in the same folder as the notebook.

2. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook Sentiment_Analysis.ipynb
   ```

3. **Run all cells** in order from top to bottom (`Kernel → Restart & Run All`).

4. All charts and confusion matrices are automatically saved as `.png` files in the same directory.

---

## Models Implemented

### Classical ML (using TF-IDF features)

| Model | Key Parameters |
|-------|---------------|
| **Logistic Regression** | `C=1.0`, `solver=lbfgs`, `multi_class=multinomial` |
| **K-Nearest Neighbors** | `k=7`, `metric=cosine` |
| **Decision Tree** | `max_depth=40`, `min_samples_split=5` |

### Deep Learning (using Embedding + sequence features)

| Model | Architecture |
|-------|-------------|
| **ANN** | Dense(512) → Dropout → Dense(256) → Dropout → Dense(128) → Softmax |
| **CNN** | Embedding → Conv1D(128, kernel=5) → GlobalMaxPool → Dense → Softmax |
| **LSTM** | Embedding → LSTM(128) → Dense(64) → Dropout → Softmax |

All deep learning models use:
- `EarlyStopping` (patience=3)  
- `Adam` optimizer  
- `categorical_crossentropy` loss  
- 80/20 train-test split + 10% validation  

---

## Results

> Exact values depend on your run. Expected range: **40–65% accuracy** across models.

A final bar chart (`model_comparison.png`) is generated comparing all 6 models side by side, with the best model highlighted in gold.

**Typical ranking (best → worst):**
1. Logistic Regression (strong TF-IDF baseline)
2. CNN
3. LSTM
4. ANN
5. Decision Tree
6. KNN

**Known challenge:** The dataset is **imbalanced** — `neutral` and `worry` dominate — so minority classes like `anger` and `boredom` have lower recall. This is reflected in the confusion matrices.

---

## Technologies Used

**Language:** Python 3

**Data Science:**
- `NumPy` — numerical computing
- `Pandas` — data manipulation
- `Matplotlib` — visualization

**Machine Learning:**
- `Scikit-Learn` — Logistic Regression, KNN, Decision Tree, TF-IDF, Label Encoding, evaluation metrics

**Deep Learning:**
- `TensorFlow / Keras` — ANN, CNN, LSTM, Tokenizer, EarlyStopping

**NLP Technique:**
- TF-IDF (for classical models)
- Word Embeddings + Sequence Padding (for deep learning models)

---

## License

Dataset: **Public Domain (CC0)** — free to use for any purpose.

Project code: MIT License — feel free to fork, modify, and use.

---

## Possible Improvements

- Use pre-trained embeddings (GloVe 100d / Word2Vec)
- Apply class weighting or SMOTE for imbalanced classes
- Try BERT / DistilBERT for state-of-the-art NLP classification
- Add a Streamlit web app for live tweet prediction
