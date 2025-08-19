# Spam Mail Detector

This is a simple machine learning project created to help me properly learn the basics of machine learning (ML) using Python. The project demonstrates how to build a spam mail detector using the Naive Bayes algorithm and the scikit-learn library.

## Project Overview
- **Goal:** Classify SMS messages as either "spam" or "ham" (not spam).
- **Dataset:** The [SMSSpamCollection](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection) dataset, which contains labeled SMS messages.
- **Techniques Used:**
  - Text preprocessing and feature extraction with `CountVectorizer`
  - Model training and evaluation with `MultinomialNB` (Naive Bayes)
  - Performance metrics: classification report and confusion matrix
  - Identifying the most "spammy" words
  - Interactive message classification via user input

## How to Run
1. Make sure you have Python 3 and the required packages installed. You can install dependencies with:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the `SMSSpamCollection` data file in your `data/` directory.
3. Run the script:
   ```bash
   python spam_classifier.py
   ```
4. Follow the prompts to classify your own messages as spam or ham.

## Why I Built This
I created this project as a hands-on way to learn and practice the core concepts of machine learning, including data preprocessing, model training, evaluation, and making predictions. It serves as a foundation for more advanced ML projects in the future.

---

*Created for learning purposes.*
