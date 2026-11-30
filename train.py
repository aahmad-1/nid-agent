from common import BRAIN_FILE, CLASSES, FEATURES, TEST_FILE, TRAIN_FILE, load, make_feature_prep

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import f1_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
import joblib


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

    table = pd.DataFrame(results).T  # 1 row per model
    table.round(4).to_csv("outputs/model_comparison.csv")
    print("\n", table.round(4))

    # accuracy hides missed rare attacks, so best model chosen by its cross validation macro-F1
    best_name = ""
    best_score = 0
    for name, scores in results.items():
        if scores["cv_macro_f1"] > best_score:
            best_name = name
            best_score = scores["cv_macro_f1"]
    print(f"\nBest model chosen by cross-validated macro-F1: {best_name}")

    brain = pipelines[best_name]
    pred = brain.predict(X_test)

    joblib.dump({"pipeline": brain, "model_name": best_name}, BRAIN_FILE)
    print(f"Saved the brain to {BRAIN_FILE}\n")
    print("Classification Report:\n", classification_report(y_test, pred, labels=CLASSES, zero_division=0))


    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=CLASSES, cmap="Blues", xticks_rotation=45)
    plt.title(f"{best_name} on KDDTest+")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=300)
    plt.close()

    ax = table[["cv_macro_f1", "test_macro_f1"]].plot.bar(
        rot=0, ylim=(0, 1.1), color=["#257de0", "#f47230"], edgecolor="white", linewidth=2)
    
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f")  # write the value on top of each bar
    ax.legend(["Cross-validation (training file)", "KDDTest+ (test file)"])
    ax.set_ylabel("Macro-F1")
    ax.set_title("Macro-F1 per model: cross-validation vs test")
    plt.tight_layout()  
    plt.savefig("outputs/macro_f1.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    main()