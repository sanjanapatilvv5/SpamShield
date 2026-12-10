import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import re
import time

from scipy.sparse import load_npz
from sklearn.metrics import confusion_matrix


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SpamShield",
    page_icon="🛡️",
    layout="wide"
)


# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")

REPORT_DIR = os.path.join(BASE_DIR, "reports")


# ==========================================
# 3. LOAD MODELS
# ==========================================

@st.cache_resource
def load_models():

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

    return vectorizer, models


vectorizer, models = load_models()


# ==========================================
# 4. TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"\S+@\S+",
        " ",
        text
    )

    text = re.sub(
        r"[^a-z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ==========================================
# 5. PREDICTION FUNCTION
# ==========================================

def predict_message(message, model):

    cleaned = clean_text(message)

    features = vectorizer.transform([cleaned])

    start = time.perf_counter()

    prediction = model.predict(features)[0]

    probabilities = model.predict_proba(features)[0]

    elapsed = (time.perf_counter() - start) * 1000

    confidence = np.max(probabilities) * 100

    label = "SPAM" if prediction == 1 else "NOT SPAM"

    return {

        "prediction": label,

        "confidence": confidence,

        "time": elapsed

    }


# ==========================================
# 6. HEADER
# ==========================================

st.title("🛡️ SpamShield")

st.subheader(
    "Intelligent Spam Detection and ML Model Comparison System"
)

st.markdown(
    "Detect suspicious messages using machine learning "
    "and compare three classification algorithms."
)

st.divider()


# ==========================================
# 7. SIDEBAR
# ==========================================

st.sidebar.title("🛡️ SpamShield")

st.sidebar.markdown("### Navigation")

page = st.sidebar.radio(

    "Select a section",

    [
        "Spam Detection",
        "Smart Model Arena",
        "Model Performance Dashboard"
    ]

)


# ==========================================
# 8. SPAM DETECTION
# ==========================================

if page == "Spam Detection":

    st.header("📩 Individual Spam Detection")

    st.write(
        "Enter a message and select the machine learning "
        "model you want to use."
    )

    selected_model = st.selectbox(

        "Choose ML Model",

        list(models.keys())

    )

    message = st.text_area(

        "Enter your message",

        height=150,

        placeholder="Type or paste your message here..."

    )

    if st.button("🔍 Analyse Message", use_container_width=True):

        if not message.strip():

            st.warning("Please enter a message.")

        else:

            result = predict_message(
                message,
                models[selected_model]
            )

            st.subheader("Prediction Result")

            if result["prediction"] == "SPAM":

                st.error("🚨 SPAM MESSAGE DETECTED")

            else:

                st.success("✅ LEGITIMATE MESSAGE")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Prediction",
                result["prediction"]
            )

            col2.metric(
                "Confidence",
                f"{result['confidence']:.2f}%"
            )

            col3.metric(
                "Prediction Time",
                f"{result['time']:.4f} ms"
            )


# ==========================================
# 9. SMART MODEL ARENA
# ==========================================

elif page == "Smart Model Arena":

    st.header("🏆 Smart Model Arena")

    st.write(
        "Let all three machine learning models analyse "
        "the same message simultaneously."
    )

    message = st.text_area(

        "Enter a message for comparison",

        height=150,

        placeholder="Enter a message to test all three models..."

    )

    if st.button("⚡ Compare All Models", use_container_width=True):

        if not message.strip():

            st.warning("Please enter a message.")

        else:

            results = []

            for model_name, model in models.items():

                result = predict_message(
                    message,
                    model
                )

                results.append({

                    "Model": model_name,

                    "Prediction": result["prediction"],

                    "Confidence (%)": round(
                        result["confidence"], 2
                    ),

                    "Prediction Time (ms)": round(
                        result["time"], 5
                    )

                })

            results_df = pd.DataFrame(results)

            st.subheader("Model Competition Results")

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

                        # ==========================================
            # MODEL DISAGREEMENT ANALYSIS
            # ==========================================

            st.divider()

            st.subheader("🧠 Model Disagreement Analysis")

            # Count predictions
            spam_votes = sum(
                r["Prediction"] == "SPAM"
                for r in results
            )

            ham_votes = len(results) - spam_votes

            total_models = len(results)

            majority = (
                "SPAM" if spam_votes > ham_votes
                else "NOT SPAM"
            )

            agreement = (
                max(spam_votes, ham_votes) / total_models
            ) * 100

            # Identify minority models
            minority_models = [
                r["Model"]
                for r in results
                if r["Prediction"] != majority
            ]

            # Agreement status
            if agreement == 100:
                status = "UNANIMOUS AGREEMENT"
                st.success(
                    "✅ All models agree on the prediction!"
                )

            else:
                status = "MODEL DISAGREEMENT"
                st.warning(
                    "⚠️ Model disagreement detected! "
                    "Manual review is recommended."
                )

            # Display main metrics
            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Majority Prediction",
                majority
            )

            col2.metric(
                "Model Agreement",
                f"{agreement:.2f}%"
            )

            col3.metric(
                "Disagreeing Models",
                str(len(minority_models))
            )

            # Vote distribution
            st.markdown("### 📊 Prediction Vote Distribution")

            vote_data = pd.DataFrame({
                "Prediction": ["SPAM", "NOT SPAM"],
                "Number of Votes": [spam_votes, ham_votes]
            })

            st.bar_chart(
                vote_data.set_index("Prediction")
            )

            # Detailed analysis
            st.markdown("### 🔍 Detailed Analysis")

            st.write(f"**Analysis Status:** {status}")

            st.write(
                f"**Spam Votes:** {spam_votes} out of {total_models}"
            )

            st.write(
                f"**Legitimate Votes:** {ham_votes} out of {total_models}"
            )

            if minority_models:

                st.error(
                    "Models disagreeing with the majority: "
                    + ", ".join(minority_models)
                )

                st.info(
                    "Interpretation: Different algorithms "
                    "identified different patterns in this message. "
                    "The message should be reviewed carefully."
                )

            else:

                st.success(
                    "Interpretation: All three algorithms "
                    "produced the same classification."
                )

            st.caption(
                "Note: Majority voting is a decision-support "
                "mechanism. Agreement between models does not "
                "guarantee that a prediction is correct."
            )

            # Confidence comparison
            st.markdown("### 📈 Model Confidence Comparison")

            chart_data = results_df.set_index("Model")[
                "Confidence (%)"
            ]

            st.bar_chart(chart_data)

            st.caption(
                "Confidence represents each model's estimated "
                "probability for its predicted class. "
                "It is not a guarantee of correctness."
            )

# ==========================================
# 10. MODEL PERFORMANCE DASHBOARD
# ==========================================

elif page == "Model Performance Dashboard":

    st.header("📊 Model Performance Dashboard")

    comparison_path = os.path.join(
        REPORT_DIR,
        "model_comparison.csv"
    )

    if os.path.exists(comparison_path):

        df = pd.read_csv(comparison_path)

        st.subheader("Model Evaluation Table")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Performance Comparison")

        metric_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        chart_df = df.set_index("Model")[metric_columns]

        st.bar_chart(chart_df)

        st.subheader("Training Time Comparison")

        training_df = df.set_index("Model")[
            ["Training Time (s)"]
        ]

        st.bar_chart(training_df)

    else:

        st.warning("Model comparison file not found.")

    st.divider()

    st.subheader("Confusion Matrices")

    matrix_files = {

        "Naive Bayes": "naive_bayes_confusion_matrix.png",

        "Logistic Regression":
            "logistic_regression_confusion_matrix.png",

        "Linear SVM": "linear_svm_confusion_matrix.png"

    }

    columns = st.columns(3)

    for column, (name, filename) in zip(
        columns,
        matrix_files.items()
    ):

        path = os.path.join(REPORT_DIR, filename)

        with column:

            st.write(name)

            if os.path.exists(path):

                st.image(
                    path,
                    use_container_width=True
                )

            else:

                st.warning("Image not found.")


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "SpamShield | Machine Learning Project | "
    "Naive Bayes • Logistic Regression • Linear SVM"
)