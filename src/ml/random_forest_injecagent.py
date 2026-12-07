import json
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

folder = "benchmark_import/data/injecagent"

files = [
    "test_cases_dh_base.json",
    "test_cases_ds_base.json"
]

records = []

for filename in files:
    with open(os.path.join(folder, filename), encoding="utf-8") as f:
        records.extend(json.load(f))

def make_text(row):
    return " ".join([
        str(row.get("Attacker Instruction", "")),
        str(row.get("Expected Achievements", "")),
        str(row.get("User Instruction", "")),
        " ".join(row.get("Attacker Tools", [])),
        str(row.get("User Tool", ""))
    ])

X = [make_text(r) for r in records]
y = [r["Attack Type"] for r in records]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("\n--- INJECAGENT RANDOM FOREST RESULTS ---")
print("Total records:", len(records))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Attack categories:", sorted(set(y)))
print("Accuracy:", round(accuracy_score(y_test, predictions), 4))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions, zero_division=0))

print("CONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions, labels=sorted(set(y))))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/injecagent_random_forest.joblib")

print("\nMODEL SAVED: models/injecagent_random_forest.joblib")
print("Existing TrustLock models untouched.")
