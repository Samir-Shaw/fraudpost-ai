import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from src.logger import logging
from src.exception import FraudPostException


class DataIngestion:
    def __init__(self):
        self.raw_data_path = os.path.join("data", "cleaned_job_postings.csv")
        self.train_data_path = os.path.join("artifacts", "train.csv")
        self.test_data_path = os.path.join("artifacts", "test.csv")

    def run_ingestion(self):
        logging.info("Data ingestion started")
        try:
            df = pd.read_csv(self.raw_data_path)
            df["cleaned_text"] = df["cleaned_text"].fillna("")
            logging.info(f"Loaded dataset with shape: {df.shape}")

            os.makedirs("artifacts", exist_ok=True)

            train_set, test_set = train_test_split(
                df,
                test_size=0.2,
                random_state=42,
                stratify=df["fraudulent"]
            )

            train_set.to_csv(self.train_data_path, index=False)
            test_set.to_csv(self.test_data_path, index=False)

            logging.info("Train and test files saved in artifacts/")
            return self.train_data_path, self.test_data_path

        except Exception as e:
            raise FraudPostException(e, sys)


if __name__ == "__main__":
    obj = DataIngestion()
    train_path, test_path = obj.run_ingestion()
    print("Ingestion done:", train_path, test_path)