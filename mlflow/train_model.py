import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import optuna
from optuna.integration.mlflow import MLflowCallback
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# -------------------------
# 1️⃣ Load Dataset
# -------------------------
df = pd.read_csv("flipkart_review.csv")  # path to your Flipkart dataset

# Check columns
print(df.columns)

# Remove duplicates and NaNs
df = df.drop_duplicates(subset=['Cleaned_Review'])
df = df.dropna(subset=['Cleaned_Review', 'Sentiment'])

# -------------------------
# 2️⃣ Clean target labels
# -------------------------
df['Sentiment'] = df['Sentiment'].astype(str).str.lower()

label_mapping = {
    'negative': 0,
    'neutral': 1,
    'positive': 2
}
df['Sentiment'] = df['Sentiment'].map(label_mapping)
df = df.dropna(subset=['Sentiment'])
df['Sentiment'] = df['Sentiment'].astype(int)

print("Target classes:", df['Sentiment'].unique())
print(df['Sentiment'].value_counts())

# -------------------------
# 3️⃣ Train/Test Split
# -------------------------
X = df['Cleaned_Review'].values
y = df['Sentiment'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -------------------------
# 4️⃣ Define Pipelines
# -------------------------
def create_pipeline(model):
    return Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ('clf', model)
    ])

# -------------------------
# 5️⃣ Define Objective for Optuna
# -------------------------
def objective(trial):
    # Choose classifier
    classifier_name = trial.suggest_categorical("classifier", ["LogisticRegression", "RandomForest", "SVM", "MultinomialNB"])

    if classifier_name == "LogisticRegression":
        model = LogisticRegression(
            C=trial.suggest_float("C", 0.1, 10.0),
            max_iter=500
        )
    elif classifier_name == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 500, step=50),
            max_depth=trial.suggest_int("max_depth", 5, 30),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            random_state=42
        )
    elif classifier_name == "SVM":
        model = SVC(
            C=trial.suggest_float("C", 0.1, 10.0),
            kernel=trial.suggest_categorical("kernel", ["linear", "rbf"]),
            gamma=trial.suggest_categorical("gamma", ["scale", "auto"]),
            probability=True
        )
    else:  # MultinomialNB
        model = MultinomialNB(
            alpha=trial.suggest_float("alpha", 0.01, 2.0)
        )

    pipeline = create_pipeline(model)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    score = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="accuracy").mean()
    return score

# -------------------------
# 6️⃣ MLflow Experiment
# -------------------------
mlflow.set_experiment("Flipkart_Review_Sentiment")
mlflc = MLflowCallback(metric_name="cv_accuracy", mlflow_kwargs={"nested": True})

# -------------------------

# 7️⃣ Run Optuna Study
# -------------------------
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20, callbacks=[mlflc])

print("Best trial:", study.best_trial.params)

# -------------------------
# 8️⃣ Train Best Model
# -------------------------
best_params = study.best_trial.params
clf_name = best_params["classifier"]

if clf_name == "LogisticRegression":
    final_model = LogisticRegression(C=best_params["C"], max_iter=500)
elif clf_name == "RandomForest":
    final_model = RandomForestClassifier(
        n_estimators=best_params["n_estimators"],
        max_depth=best_params["max_depth"],
        min_samples_split=best_params["min_samples_split"],
        random_state=42
    )
elif clf_name == "SVM":
    final_model = SVC(
        C=best_params["C"],
        kernel=best_params["kernel"],
        gamma=best_params["gamma"],
        probability=True
    )
else:
    final_model = MultinomialNB(alpha=best_params["alpha"])

pipeline = create_pipeline(final_model)
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)
train_acc = accuracy_score(y_train, pipeline.predict(X_train))
print(f"Train Accuracy: {train_acc:.4f}, Test Accuracy: {test_acc:.4f}")

# -------------------------
# 9️⃣ Log Best Model in MLflow
# -------------------------
with mlflow.start_run(run_name="Best_Model"):
    mlflow.log_params(best_params)
    mlflow.log_metric("train_accuracy", train_acc)
    mlflow.log_metric("test_accuracy", test_acc)
    mlflow.sklearn.log_model(pipeline, "best_flipkart_model")
    print("Model logged to MLflow successfully!")