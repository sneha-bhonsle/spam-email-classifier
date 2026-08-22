# Spam Email Classifier

A machine learning project that classifies text messages as **spam** or **not spam (ham)** using Natural Language Processing (NLP) and Scikit-learn.

## Overview

This project builds a text classification pipeline that:
1. Cleans and preprocesses raw message text
2. Converts text into numerical features using **TF-IDF** (Term Frequency–Inverse Document Frequency)
3. Trains a **Multinomial Naive Bayes** classifier to detect spam patterns
4. Evaluates performance using accuracy, precision, recall, and F1-score

## Dataset

- **SMS Spam Collection Dataset** — 5,572 labeled text messages (ham/spam)
- Source: UCI Machine Learning Repository / Kaggle

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn (TfidfVectorizer, MultinomialNB, model evaluation metrics)
- NLTK (stopword removal, stemming)

## Pipeline

1. **Text Cleaning** — lowercasing, removing punctuation/numbers, removing stopwords, stemming
2. **Feature Extraction** — TF-IDF vectorization (top 3,000 features)
3. **Train/Test Split** — 80/20 split, stratified to preserve class balance
4. **Model Training** — Multinomial Naive Bayes
5. **Evaluation** — accuracy, precision, recall, F1-score, confusion matrix

## Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 96.95% |
| Precision | 99.15% |
| Recall    | 77.85% |
| F1 Score  | 87.22% |

**Confusion Matrix:**
```
[[965   1]
 [ 33 116]]
```

### Key takeaway

The model achieves very high **precision (99%)** — meaning almost no legitimate messages are incorrectly flagged as spam (only 1 false positive out of 966 ham messages). This trade-off comes at the cost of **recall (78%)**, meaning some spam messages slip through undetected (33 out of 149 spam messages). This is a common and often desirable trade-off for spam filters, since falsely blocking a real message is usually more costly than letting an occasional spam message through.

## How to Run

```bash
pip install pandas numpy scikit-learn nltk joblib
python spam_classifier.py
```

Make sure `spam.csv` is in the same directory as `spam_classifier.py`.

## Future Improvements

- Try alternative models (Logistic Regression, SVM) and compare performance
- Use n-grams (e.g., bigrams) to capture phrases like "free money"
- Tune hyperparameters (e.g., Naive Bayes alpha) with GridSearchCV
- Address class imbalance to improve recall
- Build a simple web interface (Flask/Streamlit) for live predictions
