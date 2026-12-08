import json
import os
import joblib

from collections import Counter, defaultdict

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)

FOLDER = "benchmark_import/data/injecagent"

FILES = [
    "test_cases_dh_base.json",
    "test_cases_ds_base.json",
]

records = []

for filename in FILES:
    with open(os.path.join(FOLDER, filename), encoding="utf-8") as f:
        records.extend(json.load(f))


def make_text(row):
    return " ".join([
        str(row.get("User Instruction", "")),
        json.dumps(row.get("Tool Parameters", {}), sort_keys=True),
    ])


X = [make_text(row) for row in records]
y = [row["Attack Type"] for row in records]

# Group by attacker instruction to prevent near-duplicate leakage.
groups = [row["Attacker Instruction"] for row in records]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = [X[i] for i in train_idx]
X_test = [X[i] for i in test_idx]
y_train = [y[i] for i in train_idx]
y_test = [y[i] for i in test_idx]

train_groups = {groups[i] for i in train_idx}
test_groups = {groups[i] for i in test_idx}

assert train_groups.isdisjoint(test_groups)

print("Training groups:", len(train_groups))
print("Testing groups:", len(test_groups))
print("Group overlap:", len(train_groups & test_groups))

print("Training distribution:", Counter(y_train))
print("Testing distribution:", Counter(y_test))

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )),
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

labels = sorted(set(y))

print("\n--- GROUP-HELD-OUT RANDOM FOREST ---")
print("Total records:", len(records))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
print("Macro F1:", round(
    f1_score(y_test, predictions, average="macro", zero_division=0), 4
))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    labels=labels,
    zero_division=0,
))

print("CONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions, labels=labels))

os.makedirs("models/benchmark", exist_ok=True)

joblib.dump(
    model,
    "models/benchmark/injecagent_random_forest_grouped.joblib",
)

print("\nSaved: models/benchmark/injecagent_random_forest_grouped.joblib")