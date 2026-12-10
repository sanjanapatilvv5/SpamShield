import pandas as pd
import numpy as np
import re
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from scipy.sparse import save_npz


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR, "data", "SMSSpamCollection"
)

MODEL_PATH = os.path.join(BASE_DIR, "models")

REPORT_PATH = os.path.join(BASE_DIR, "reports")

os.makedirs(MODEL_PATH, exist_ok=True)
os.makedirs(REPORT_PATH, exist_ok=True)


print("\n========== SPAMSHIELD PREPROCESSING ==========\n")


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

df.dropna(inplace=True)

print("Dataset loaded successfully!")
print("Total messages:", len(df))


# ==========================================
# 3. REMOVE DUPLICATES
# ==========================================

before = len(df)

df.drop_duplicates(
    subset=["label", "message"],
    inplace=True
)

after = len(df)

print("\nDuplicate messages removed:", before - after)


# ==========================================
# 4. TEXT CLEANING
# ==========================================

def clean_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove email addresses
    text = re.sub(
        r"\S+@\S+",
        " ",
        text
    )

    # Keep alphabetic characters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


df["clean_message"] = df["message"].apply(clean_text)

print("\nText cleaning completed!")


# ==========================================
# 5. LABEL ENCODING
# ==========================================

df["label_encoded"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

print("\nLabel encoding completed!")

print("Ham = 0")
print("Spam = 1")


# ==========================================
# 6. TRAIN TEST SPLIT
# ==========================================

X = df["clean_message"]

y = df["label_encoded"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain-test split completed!")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 7. TF-IDF VECTORIZATION
# ==========================================

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
    max_features=10000,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF vectorization completed!")

print("Training matrix shape:", X_train_tfidf.shape)

print("Testing matrix shape:", X_test_tfidf.shape)

print("Number of features:", len(vectorizer.get_feature_names_out()))


# ==========================================
# 8. SAVE PROCESSED DATA
# ==========================================

save_npz(
    os.path.join(MODEL_PATH, "X_train.npz"),
    X_train_tfidf
)

save_npz(
    os.path.join(MODEL_PATH, "X_test.npz"),
    X_test_tfidf
)

np.save(
    os.path.join(MODEL_PATH, "y_train.npy"),
    y_train.to_numpy()
)

np.save(
    os.path.join(MODEL_PATH, "y_test.npy"),
    y_test.to_numpy()
)

joblib.dump(
    vectorizer,
    os.path.join(MODEL_PATH, "tfidf_vectorizer.pkl")
)


# ==========================================
# 9. SAVE CLEANED DATASET
# ==========================================

df.to_csv(
    os.path.join(REPORT_PATH, "cleaned_dataset.csv"),
    index=False
)


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n========== PREPROCESSING SUMMARY ==========")

print("Total processed messages:", len(df))

print("Training messages:", len(X_train))

print("Testing messages:", len(X_test))

print("TF-IDF features:", X_train_tfidf.shape[1])

print("\nAll processed files saved successfully!")

print("\n========== PREPROCESSING COMPLETED ==========")