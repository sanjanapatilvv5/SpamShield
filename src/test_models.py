import os
import re
import time
import joblib
import pandas as pd

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

vectorizer = joblib.load(
    os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
)

models = {
    "Naive Bayes": joblib.load(
        os.path.join(MODEL_DIR, "naive_bayes.pkl")
    ),

    "Logistic Regression": joblib.load(
        os.path.join(MODEL_DIR, "logistic_regression.pkl")
    ),

    "Linear SVM": joblib.load(
        os.path.join(MODEL_DIR, "linear_svm.pkl")
    )
}


# ==========================================
# 3. TEXT CLEANING
# ==========================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"\S+@\S+", " ", text)

    text = re.sub(r"[^a-z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================
# 4. TEST DATA
# ==========================================

test_cases = [

    {
        "message": "Congratulations! You won a free prize. Call now!",
        "expected": "SPAM"
    },

    {
        "message": "Hey, are we meeting tomorrow for lunch?",
        "expected": "HAM"
    },

    {
        "message": "URGENT! Claim your cash reward immediately!",
        "expected": "SPAM"
    },

    {
        "message": "Please bring your notebook to class tomorrow.",
        "expected": "HAM"
    },

    {
        "message": "You have won a free vacation. Click here to claim.",
        "expected": "SPAM"
    },

    {
        "message": "I will call you when I reach home.",
        "expected": "HAM"
    },

    {
        "message": "WINNER! Get your free mobile recharge now!",
        "expected": "SPAM"
    },

    {
        "message": "Happy birthday! Hope you have a wonderful day.",
        "expected": "HAM"
    },

    {
        "message": "Your account has been selected for a cash prize.",
        "expected": "SPAM"
    },

    {
        "message": "Can you send me the assignment before evening?",
        "expected": "HAM"
    }

]


# ==========================================
# 5. TEST ALL MODELS
# ==========================================

results = []

print("\n========== SPAMSHIELD TESTING ==========\n")

for index, case in enumerate(test_cases, start=1):

    message = case["message"]

    expected = case["expected"]

    cleaned = clean_text(message)

    features = vectorizer.transform([cleaned])

    print(f"\nTEST CASE {index}")
    print("Message:", message)
    print("Expected:", expected)

    for model_name, model in models.items():

        start = time.perf_counter()

        prediction = model.predict(features)[0]

        elapsed = (time.perf_counter() - start) * 1000

        predicted_label = (
            "SPAM" if prediction == 1 else "HAM"
        )

        correct = predicted_label == expected

        results.append({

            "Test Case": index,

            "Message": message,

            "Expected": expected,

            "Model": model_name,

            "Predicted": predicted_label,

            "Correct": correct,

            "Prediction Time (ms)": elapsed

        })

        print(
            f"{model_name}: {predicted_label} | "
            f"{'PASS' if correct else 'FAIL'}"
        )


# ==========================================
# 6. SAVE TEST RESULTS
# ==========================================

results_df = pd.DataFrame(results)

output_path = os.path.join(
    REPORT_DIR,
    "test_results.csv"
)

results_df.to_csv(output_path, index=False)


# ==========================================
# 7. MODEL-WISE TEST SUMMARY
# ==========================================

print("\n========== TEST SUMMARY ==========\n")

summary = results_df.groupby("Model").agg(

    Total_Tests=("Correct", "count"),

    Passed=("Correct", "sum"),

    Failed=("Correct", lambda x: (~x).sum()),

    Accuracy=("Correct", "mean")

)

summary["Accuracy"] *= 100

print(summary.round(2).to_string())


# ==========================================
# 8. FINAL RESULT
# ==========================================

print("\nDetailed test results saved to:")

print(output_path)

print("\n========== TESTING COMPLETED ==========")