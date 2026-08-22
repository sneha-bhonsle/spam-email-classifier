# =========================================================
# SPAM EMAIL CLASSIFIER
# A beginner-friendly machine learning project
# =========================================================

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib

# STEP 0: Download NLTK stopwords (only runs once)
nltk.download('stopwords')

# STEP 1: Load the dataset
df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'text']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

print("First 5 rows of the dataset:")
print(df.head())
print("\nHow many spam vs ham messages we have:")
print(df['label'].value_counts())

# STEP 2: Clean the text
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)

df['clean_text'] = df['text'].apply(clean_text)

print("\nExample of original vs cleaned text:")
print("Original:", df['text'].iloc[0])
print("Cleaned: ", df['clean_text'].iloc[0])

# STEP 3: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'],
    df['label'],
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)

# STEP 4: Convert text into numbers using TF-IDF
tfidf = TfidfVectorizer(max_features=3000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# STEP 5: Train the model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# STEP 6: Evaluate the model
y_pred = model.predict(X_test_tfidf)

print("\n========== MODEL PERFORMANCE ==========")
print("Accuracy:  ", round(accuracy_score(y_test, y_pred), 4))
print("Precision: ", round(precision_score(y_test, y_pred), 4))
print("Recall:    ", round(recall_score(y_test, y_pred), 4))
print("F1 Score:  ", round(f1_score(y_test, y_pred), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nFull Classification Report:")
print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))

# STEP 7: Save the trained model
joblib.dump(model, 'spam_model.pkl')
joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
print("\nModel and vectorizer saved as 'spam_model.pkl' and 'tfidf_vectorizer.pkl'")

# STEP 8: Try it on your own custom message
def predict_message(message):
    cleaned = clean_text(message)
    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)[0]
    return "SPAM" if prediction == 1 else "NOT SPAM (ham)"

test_messages = [
    "Congratulations! You've won a $1000 gift card. Click here to claim now!",
    "Hey, are we still meeting for lunch tomorrow?",
]

print("\n========== TESTING CUSTOM MESSAGES ==========")
for msg in test_messages:
    print(f"Message: {msg}")
    print(f"Prediction: {predict_message(msg)}\n")