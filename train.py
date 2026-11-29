from common import BRAIN_FILE, CLASSES, FEATURES, TEST_FILE, TRAIN_FILE, load, make_feature_prep

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline


SEED = 42


# class_weight=balanced needed so rarer classes arent ignored by the trees & penalisation is fair
models = {
    "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
    "Gaussian Naive Bayes": GaussianNB()
}


def main():
    os.makedirs("outputs", exist_ok=True)

    train = load(TRAIN_FILE)
    test = load(TEST_FILE)
    X_train, y_train = train[FEATURES], train["category"]
    X_test, y_test = test[FEATURES], test["category"]

    print(f"Dimensions of the Training set: {train.shape}")
    print(f"Dimensions of the Test set: {test.shape}\n")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results = {}    # model name & its 3 scores
    pipelines = {}  # model name & trained pipeline

    for name, model in models.items():

        pipeline = Pipeline([("prep", make_feature_prep()), ("model", model)])
        cv_f1 = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="f1_macro")

        pipeline.fit(X_train, y_train) 
        pred = pipeline.predict(X_test)

        results[name] = {
            "cv_macro_f1": cv_f1.mean(),
            "test_accuracy": pipeline.score(X_test, y_test),
            "test_macro_f1": f1_score(y_test, pred, average="macro"),
        }
        pipelines[name] = pipeline
        print(f"{name}: CV macro-F1 {results[name]['cv_macro_f1']:.4f}, "
              f"test macro-F1 {results[name]['test_macro_f1']:.4f}")

    results = pd.DataFrame(results).T  # 1 row per model
    results.round(4).to_csv("outputs/model_comparison.csv")
    print("\n", results.round(4))
