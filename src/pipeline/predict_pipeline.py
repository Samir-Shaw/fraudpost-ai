import os
import re
import sys
import numpy as np
from scipy.sparse import hstack
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from src.logger import logging
from src.exception import FraudPostException
from src.utils import load_object

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", "", text)

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    words = text.split()
    cleaned_words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words and len(word) > 2
    ]
    return " ".join(cleaned_words)


class PredictPipeline:
    def __init__(self):
        self.model_path = os.path.join("artifacts", "model.pkl")
        self.tfidf_path = os.path.join("artifacts", "tfidf.pkl")

    def predict(
        self,
        title,
        company_profile,
        description,
        requirements,
        benefits,
        telecommuting=0,
        has_company_logo=0,
        has_questions=0,
    ):
        try:
            model = load_object(self.model_path)
            tfidf = load_object(self.tfidf_path)

            full_text = f"{title} {company_profile} {description} {requirements} {benefits}"
            cleaned = clean_text(full_text)

            text_vector = tfidf.transform([cleaned])
            meta_features = np.array([[telecommuting, has_company_logo, has_questions]])
            final_input = hstack([text_vector, meta_features])

            pred = model.predict(final_input)[0]
            prob = model.predict_proba(final_input)[0][1]

            label = "FAKE JOB" if pred == 1 else "REAL JOB"
            scam_probability = round(float(prob) * 100, 2)

            logging.info(f"Prediction: {label} ({scam_probability}%)")
            return label, scam_probability

        except Exception as e:
            raise FraudPostException(e, sys)


if __name__ == "__main__":
    pipeline = PredictPipeline()
    label, prob = pipeline.predict(
        title="Work From Home Data Entry Clerk - Earn $5000/week",
        company_profile="",
        description="Urgent hiring! No experience needed. Just pay $50 registration fee via wire transfer to start today.",
        requirements="Basic typing skills, internet connection.",
        benefits="Weekly cash bonus, flexible hours.",
        telecommuting=1,
        has_company_logo=0,
        has_questions=0,
    )
    print(f"Result: {label} | Scam Probability: {prob}%")