import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import load_npz

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(BASE_DIR, "models")
REPORT_PATH = os.path.join(BASE_DIR, "reports")

os.makedirs(MODEL_PATH, exist_ok=True)
os.makedirs(REPORT_PATH, exist_ok=True)

print("\n========== SPAMSHIELD MODEL TRAINING ==========\n")


# ==========================================
# 2. LOAD PROCESSED DATA
# ==========================================

X_train = load_npz(
    os.path.join(MODEL_PATH, "X_train.npz")
)

X_test = load_npz(
    os.path.join(MODEL_PATH, "X_test.npz")
)

y_train = np.load(
    os.path.join(MODEL_PATH, "y_train.npy")
)

y_test = np.load(
    os.path.join(MODEL_PATH, "y_test.npy")
)

print("Processed data loaded successfully!")

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])
print("Number of features:", X_train.shape[1])


# ==========================================
# 3. INITIALISE MODELS
# ==========================================

models = {

    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Linear SVM": SVC(
        kernel="linear",
        probability=True,
        random_state=42
    )

}


# ==========================================
# 4. TRAIN AND EVALUATE MODELS
# ==========================================

results = []

trained_models = {}

for model_name, model in models.items():

    print("\n===================================")
    print("Training:", model_name)
    print("===================================")

    # Training time
    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    # Prediction time
    prediction_times = []

    for _ in range(10):

        start_time = time.perf_counter()

        predictions = model.predict(X_test)

        elapsed = time.perf_counter() - start_time

        prediction_times.append(elapsed)

    average_prediction_time = np.mean(prediction_times)

    prediction_time_per_message = (
        average_prediction_time / len(y_test)
    ) * 1000

    # Evaluation metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    # Store results
    results.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1,

        "Training Time (s)": training_time,

        "Prediction Time (ms/message)": prediction_time_per_message

    })

    trained_models[model_name] = model

    # Save trained model
    model_filename = (
        model_name.lower().replace(" ", "_") + ".pkl"
    )

    joblib.dump(
        model,
        os.path.join(MODEL_PATH, model_filename)
    )

    print("\nAccuracy:", round(accuracy * 100, 2), "%")

    print("Precision:", round(precision * 100, 2), "%")

    print("Recall:", round(recall * 100, 2), "%")

    print("F1 Score:", round(f1 * 100, 2), "%")

    print("Training Time:", round(training_time, 4), "seconds")

    print(
        "Prediction Time:",
        round(prediction_time_per_message, 6),
        "ms/message"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Ham", "Spam"],
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Ham", "Spam"],
        yticklabels=["Ham", "Spam"]
    )

    plt.title(f"{model_name} - Confusion Matrix")

    plt.xlabel("Predicted Label")

    plt.ylabel("Actual Label")

    plt.tight_layout()

    safe_name = model_name.lower().replace(" ", "_")

    plt.savefig(
        os.path.join(
            REPORT_PATH,
            f"{safe_name}_confusion_matrix.png"
        )
    )

    plt.close()


# ==========================================
# 5. CREATE COMPARISON TABLE
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

results_df.to_csv(
    os.path.join(
        REPORT_PATH,
        "model_comparison.csv"
    ),
    index=False
)

print("\n========== MODEL COMPARISON ==========\n")

print(results_df.to_string(index=False))


# ==========================================
# 6. PERFORMANCE COMPARISON GRAPH
# ==========================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

plot_data = results_df.set_index("Model")[metrics]

ax = plot_data.plot(
    kind="bar",
    figsize=(11, 6),
    ylim=(0, 1.05)
)

plt.title("Machine Learning Model Performance Comparison")

plt.ylabel("Score")

plt.xlabel("Machine Learning Models")

plt.xticks(rotation=0)

plt.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    os.path.join(
        REPORT_PATH,
        "model_performance_comparison.png"
    )
)

plt.close()


# ==========================================
# 7. TRAINING TIME COMPARISON
# ==========================================

plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="Training Time (s)"
)

plt.title("Model Training Time Comparison")

plt.xlabel("Machine Learning Model")

plt.ylabel("Training Time (seconds)")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    os.path.join(
        REPORT_PATH,
        "training_time_comparison.png"
    )
)

plt.close()


# ==========================================
# 8. SAVE BEST MODEL INFORMATION
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    os.path.join(MODEL_PATH, "best_model.pkl")
)

with open(
    os.path.join(REPORT_PATH, "best_model.txt"),
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "Best model based on F1 Score: "
        + best_model_name
    )

print("\nBest model based on F1 Score:", best_model_name)


# ==========================================
# 9. FINAL SUMMARY
# ==========================================

print("\nAll trained models saved successfully!")

print("Comparison table saved successfully!")

print("Confusion matrices generated successfully!")

print("Performance graphs generated successfully!")

print("\n========== MODEL TRAINING COMPLETED ==========")