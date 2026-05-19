# 🛡️ Phishing Email Classifier using NLP & Machine Learning
## MCA Final Year Project

---

## 📌 Project Overview
This project builds a machine learning system that 
automatically detects whether an email is:
- 🔴 **Phishing** - Fraudulent email
- 🟡 **Spam** - Unwanted email
- 🟢 **Legitimate** - Safe email

---

## 🛠️ Technologies Used
- Python 3.8+
- Pandas, NumPy
- Scikit-learn
- NLTK
- Streamlit
- Matplotlib, Seaborn

---

## 📁 Project Structure



# Setup environment
====
python -m venv venv
====


===
venv\Scripts\activate
===

===
python -m pip install --upgrade pip
===

==
pip install -r requirements.txt
==

# Download NLTK
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('punkt_tab')"


======
# Train Model  <-- FIRST
python src/train_model.py

# Test Predictions  <-- OPTIONAL
python src/predict.py

# Run Web App  <-- FINAL
streamlit run app.py
=====