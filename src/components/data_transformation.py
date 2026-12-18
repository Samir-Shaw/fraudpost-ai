import os
import sys
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from src.logger import logging
from src.exception import FraudPostException
from src.utils import save_object


class DataTransformation:
    def __init__(self):
        self.tfidf_path = os.path.join("artifacts", "tfidf.pkl")
        self.meta_cols = ["telecommuting", "has_company_logo", "has_questions"]

    def run_transformation(self, train_path, test_path):
        logging.info("Data transformation started")
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            train_df["cleaned_text"] = train_df["cleaned_text"].fillna("")
            test_df["cleaned_text"] = test_df["cleaned_text"].fillna("")

            y_train = train_df["fraudulent"].values
            y_test = test_df["fraudulent"].values

            tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
            X_train_tfidf = tfidf.fit_transform(train_df["cleaned_text"])
            X_test_tfidf = tfidf.transform(test_df["cleaned_text"])

            X_train_final = hstack([X_train_tfidf, train_df[self.meta_cols].values])
            X_test_final = hstack([X_test_tfidf, test_df[self.meta_cols].values])

            save_object(self.tfidf_path, tfidf)
            logging.info(f"Saved TF-IDF vectorizer to {self.tfidf_path}")

            return X_train_final, X_test_final, y_train, y_test

        except Exception as e:
            raise FraudPostException(e, sys)


if __name__ == "__main__":
    transformer = DataTransformation()
    X_train, X_test, y_train, y_test = transformer.run_transformation(
        "artifacts/train.csv", "artifacts/test.csv"
    )
    print("Transformation done!")
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)