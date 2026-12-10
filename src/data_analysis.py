import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
import os

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "SMSSpamCollection")
REPORT_PATH = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_PATH, exist_ok=True)

# Load dataset
print("\n========== SPAMSHIELD DATA ANALYSIS ==========\n")

df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

# Basic dataset information
print("1. DATASET OVERVIEW")
print("---------------------------")

print("Total messages:", len(df))
print("Total columns:", len(df.columns))
print("\nFirst five messages:")
print(df.head())

# Check missing values
print("\n2. MISSING VALUES")
print("---------------------------")
print(df.isnull().sum())

# Class distribution
print("\n3. CLASS DISTRIBUTION")
print("---------------------------")

label_counts = df["label"].value_counts()

print(label_counts)

spam_count = label_counts.get("spam", 0)
ham_count = label_counts.get("ham", 0)

spam_percentage = (spam_count / len(df)) * 100
ham_percentage = (ham_count / len(df)) * 100

print(f"\nSpam percentage: {spam_percentage:.2f}%")
print(f"Ham percentage: {ham_percentage:.2f}%")

# Message length analysis
df["message_length"] = df["message"].apply(len)

print("\n4. MESSAGE LENGTH ANALYSIS")
print("---------------------------")

print(df.groupby("label")["message_length"].describe())

# Word frequency analysis
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text.split()

spam_words = []

for message in df[df["label"] == "spam"]["message"]:
    spam_words.extend(clean_text(message))

ham_words = []

for message in df[df["label"] == "ham"]["message"]:
    ham_words.extend(clean_text(message))

print("\n5. MOST COMMON SPAM WORDS")
print("---------------------------")

print(Counter(spam_words).most_common(15))

print("\n6. MOST COMMON HAM WORDS")
print("---------------------------")

print(Counter(ham_words).most_common(15))

# Visualisation 1: Class distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="label")

plt.title("Spam vs Ham Message Distribution")
plt.xlabel("Message Category")
plt.ylabel("Number of Messages")

plt.tight_layout()
plt.savefig(os.path.join(REPORT_PATH, "class_distribution.png"))
plt.show()

# Visualisation 2: Message length distribution
plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="message_length",
    hue="label",
    bins=40,
    kde=True
)

plt.title("Message Length Distribution")
plt.xlabel("Message Length (Characters)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(os.path.join(REPORT_PATH, "message_length.png"))
plt.show()

# Visualisation 3: Top spam words
top_spam_words = Counter(spam_words).most_common(15)

words, frequencies = zip(*top_spam_words)

plt.figure(figsize=(10, 6))

sns.barplot(x=list(frequencies), y=list(words))

plt.title("Top 15 Most Common Spam Words")
plt.xlabel("Frequency")
plt.ylabel("Words")

plt.tight_layout()
plt.savefig(os.path.join(REPORT_PATH, "top_spam_words.png"))
plt.show()

print("\n========== ANALYSIS COMPLETED ==========")
print("Charts saved successfully in the reports folder.")