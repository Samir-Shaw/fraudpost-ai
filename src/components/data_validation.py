import sys
import pandas as pd
from src.logger import logging
from src.exception import FraudPostException


class DataValidation:
    def __init__(self):
        self.required_columns = [
            "cleaned_text",
            "telecommuting",
            "has_company_logo",
            "has_questions",
            "fraudulent"
        ]

    def validate_data(self, file_path):
        logging.info(f"Data validation started for: {file_path}")
        try:
            df = pd.read_csv(file_path)

            if df.empty:
                raise ValueError("Dataset is empty.")

            missing_cols = [
                col for col in self.required_columns if col not in df.columns
            ]
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")

            unique_labels = set(df["fraudulent"].unique())
            if unique_labels != {0, 1}:
                raise ValueError(f"Unexpected target labels: {unique_labels}")

            logging.info(f"Validation passed for: {file_path}")
            return True

        except Exception as e:
            raise FraudPostException(e, sys)


if __name__ == "__main__":
    validator = DataValidation()
    print("Train valid:", validator.validate_data("artifacts/train.csv"))
    print("Test valid:", validator.validate_data("artifacts/test.csv"))