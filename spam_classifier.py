import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

PATH = "data/SMSSpamCollection" # Adjust depending on your data directory structure

df = pd.read_csv(PATH, sep="\t", names=["label", "message"], quoting=3)
print(f"Data loaded from {PATH} with shape: {df.shape}, \nhead:\n{df.head()}")

label_mapping = {"ham": 0, "spam": 1}
df["label"] = df["label"].map(label_mapping)

X_train, X_test, y_train, y_test = train_test_split(
    df["message"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

vectorizer = CountVectorizer()
X_train_counts = vectorizer.fit_transform(X_train)
X_test_counts = vectorizer.transform(X_test)

print(f"Training data shape: {X_train_counts.shape}, Test data shape: {X_test_counts.shape}")

nb = MultinomialNB(alpha=1.0)
nb.fit(X_train_counts, y_train)

y_pred = nb.predict(X_test_counts)
print(f"Classification report:\n{classification_report(y_test, y_pred, target_names=['ham', 'spam'])}")
print(f"Confusion matrix:\n{confusion_matrix(y_test, y_pred)}")

log_probs = nb.feature_log_prob_
spam_log_probs = log_probs[1]
ham_log_probs = log_probs[0]

lift = spam_log_probs - ham_log_probs
idx = np.argsort(lift)[-20:][::-1]

vocab = vectorizer.get_feature_names_out()
spammy_words = [(vocab[i], float(lift[i])) for i in idx]
print(f"Top 20 spammy words: \n - {"\n - ".join([f'{word} ({score:.2f})' for word, score in spammy_words])}")

samples = [
"URGENT! You have won a free entry to the Bahamas!",
"Hey, are we still on for the meeting tomorrow?",
]
print("\n")
while True:
    sample = input("Enter a message to classify if it is spam or ham (or 'exit' to quit): ")
    if sample.lower() == 'exit':
        break
    sample_counts = vectorizer.transform([sample])
    prediction = nb.predict(sample_counts)
    print(f"Prediction: {"spam" if prediction[0] == 1 else "ham"}\n")