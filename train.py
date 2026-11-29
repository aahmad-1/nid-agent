from common import BRAIN_FILE, CLASSES, FEATURES, TEST_FILE, TRAIN_FILE, load, make_feature_prep

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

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

