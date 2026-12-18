import os
import sys
import time
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, roc_auc_score, classification_report

from src.logger import logging
from src.exception import FraudPostException
from src.utils import save_object


class ModelTrainer:
    def __init__(self):
        self.model_path = os.path.join("artifacts", "model.pkl")

    def run_training(self, X_train, X_test, y_train, y_test):
        logging.info("Model training started")
        try:
            scale_weight = (y_train == 0).sum() / (y_train == 1).sum()

            models = {
                "Logistic Regression": LogisticRegression(
                    class_weight="balanced", max_iter=1000, random_state=42
                ),
                "Multinomial Naive Bayes": MultinomialNB(),
                "Linear SVM": CalibratedClassifierCV(
                    LinearSVC(class_weight="balanced", random_state=42), cv=3
                ),
                "Random Forest": RandomForestClassifier(
                    n_estimators=100,
                    max_depth=25,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                ),
                # "XGBoost": XGBClassifier(
                #     n_estimators=100,
                #     max_depth=4,
                #     tree_method="hist",
                #     scale_pos_weight=scale_weight,
                #     eval_metric="logloss",
                #     random_state=42,
                #     n_jobs=-1
                # ),
                # "CatBoost": CatBoostClassifier(
                #     iterations=100,
                #     depth=4,
                #     learning_rate=0.1,
                #     auto_class_weights="Balanced",
                #     thread_count=-1,
                #     verbose=0,
                #     random_state=42
                # ),
            }

            best_model_name = None
            best_model = None
            best_f1 = 0.0

            for name, model in models.items():
                start = time.time()
                print(f"Training {name}...", end=" ", flush=True)

                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_prob = model.predict_proba(X_test)[:, 1]

                f1 = f1_score(y_test, y_pred)
                auc = roc_auc_score(y_test, y_prob)
                elapsed = time.time() - start

                print(f"Done in {elapsed:.1f}s | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")
                logging.info(f"{name} -> F1: {f1:.4f}, ROC-AUC: {auc:.4f}, Time: {elapsed:.1f}s")

                if f1 > best_f1:
                    best_f1 = f1
                    best_model_name = name
                    best_model = model

            print(f"\nBest Model: {best_model_name} (F1: {best_f1:.4f})")
            print("\nClassification Report:")
            print(classification_report(y_test, best_model.predict(X_test)))

            save_object(self.model_path, best_model)
            logging.info(f"Saved best model ({best_model_name}) to {self.model_path}")

            return best_model_name, best_f1

        except Exception as e:
            raise FraudPostException(e, sys)


if __name__ == "__main__":
    from src.components.data_ingestion import DataIngestion
    from src.components.data_validation import DataValidation
    from src.components.data_transformation import DataTransformation

    train_path, test_path = DataIngestion().run_ingestion()
    validator = DataValidation()
    validator.validate_data(train_path)
    validator.validate_data(test_path)

    X_train, X_test, y_train, y_test = DataTransformation().run_transformation(
        train_path, test_path
    )

    ModelTrainer().run_training(X_train, X_test, y_train, y_test)