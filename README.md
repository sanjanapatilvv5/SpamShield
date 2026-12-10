\# 🛡️ SpamShield – Intelligent SMS Spam Detection System



SpamShield is a machine learning-based SMS spam detection system that identifies whether a text message is \*\*Spam\*\* or \*\*Ham (Legitimate)\*\*. It compares multiple machine learning algorithms and provides an interactive dashboard for predictions and performance analysis.



\## 📌 Project Overview



Spam messages are a growing problem in digital communication. They can contain fraudulent links, unwanted advertisements, and misleading offers.



SpamShield uses Natural Language Processing (NLP) and machine learning techniques to classify messages automatically and help users identify potentially unwanted messages.



\## 🎯 Objectives



\- Analyse and understand SMS message patterns.

\- Preprocess text data for machine learning.

\- Train and compare multiple classification algorithms.

\- Evaluate models using standard performance metrics.

\- Predict whether a new message is spam or legitimate.

\- Provide an interactive dashboard for model comparison.



\## 🧰 Technologies Used



\- \*\*Programming Language:\*\* Python

\- \*\*Machine Learning:\*\* Scikit-learn

\- \*\*Data Processing:\*\* Pandas, NumPy

\- \*\*Text Processing:\*\* TF-IDF Vectorization

\- \*\*Data Visualization:\*\* Matplotlib, Seaborn

\- \*\*Web Application:\*\* Streamlit

\- \*\*Model Storage:\*\* Joblib



\## 🤖 Machine Learning Algorithms



SpamShield compares three classification algorithms:



1\. Linear Support Vector Machine (SVM)

2\. Multinomial Naive Bayes

3\. Logistic Regression



TF-IDF (Term Frequency–Inverse Document Frequency) converts text messages into numerical features that machine learning algorithms can understand.



\## 📊 Model Performance



The following results were obtained on the held-out test dataset:



| Algorithm | Accuracy | Precision | Recall | F1 Score |

|---|---:|---:|---:|---:|

| Linear SVM | 98.26% | 95.20% | 90.84% | 92.97% |

| Naive Bayes | 96.91% | 100.00% | 75.57% | 86.09% |

| Logistic Regression | 95.65% | 97.78% | 67.18% | 79.64% |



\*\*Best Performing Model:\*\* Linear SVM, based on its highest F1 score.



\## ✨ Key Features



\- SMS spam and legitimate message classification.

\- Comparison of three machine learning algorithms.

\- Interactive Streamlit dashboard.

\- Model performance visualizations.

\- Confusion matrix analysis.

\- Smart Model Arena for comparing predictions from different models.

\- Manual test examples for checking prediction behaviour.



\## 📁 Project Structure



```text

SpamShield/

│

├── data/                  # SMS dataset

├── models/                # Trained models and TF-IDF vectorizer

├── notebooks/             # Jupyter notebooks

├── reports/               # Analysis charts and evaluation results

├── src/                   # Data processing, training and testing scripts

│

├── app.py                 # Streamlit application

├── requirements.txt       # Project dependencies

├── README.md              # Project documentation

└── .gitignore             # Files excluded from Git

```



\## ⚙️ Installation and Setup



\### 1. Clone the repository



```bash

git clone https://github.com/sanjanapatilvv5/SpamShield.git

```



\### 2. Open the project directory



```bash

cd SpamShield

```



\### 3. Create a virtual environment



```bash

python -m venv venv

```



\### 4. Activate the environment



\*\*Windows PowerShell:\*\*



```powershell

.\\venv\\Scripts\\Activate.ps1

```



\### 5. Install dependencies



```bash

pip install -r requirements.txt

```



\### 6. Run the application



```bash

streamlit run app.py

```



The application will open in your browser.



\## 🧪 Testing



The project includes a separate testing script:



```bash

python src/test\_models.py

```



A manually selected set of 10 example messages was tested with all three models. All 30 predictions in this small test were correct. This is a functional test and should not be confused with the held-out test-set performance reported above.



\## 📂 Dataset



The project uses the \*\*SMS Spam Collection Dataset\*\* from the UCI Machine Learning Repository.



The dataset contains SMS messages labelled as spam or ham. This project currently focuses on SMS classification; it does not claim to have been trained on a separate email dataset.



Dataset source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection



\## 🔮 Future Enhancements



\- Extend classification to email datasets.

\- Add more machine learning algorithms.

\- Improve detection of suspicious links and phishing messages.

\- Add model disagreement analysis.

\- Explore real-time message classification integrations.



\## 👩‍💻 Author



\*\*Sanjana Patil\*\*



GitHub: https://github.com/sanjanapatilvv5



\---



\*SpamShield – Making digital communication safer through machine learning.\*

