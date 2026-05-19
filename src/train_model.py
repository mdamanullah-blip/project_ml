# ============================================
# FILE: src/train_model.py
# PURPOSE: Train and save ML models
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import preprocess_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report, 
                              confusion_matrix)
from sklearn.preprocessing import LabelEncoder

# ============================================
# STEP 1: LOAD DATASET
# ============================================
print("=" * 50)
print("STEP 1: Loading Dataset...")
print("=" * 50)

df = pd.read_csv('dataset/emails.csv')
print(f"✅ Dataset loaded successfully!")
print(f"📊 Total emails: {len(df)}")
print(f"\n📋 Label Distribution:")
print(df['label'].value_counts())
print(f"\n🔍 Sample Data:")
print(df.head())

# ============================================
# STEP 2: PREPROCESS TEXT
# ============================================
print("\n" + "=" * 50)
print("STEP 2: Preprocessing Email Text...")
print("=" * 50)

df['cleaned_text'] = df['text'].apply(preprocess_text)
print("✅ Text preprocessing completed!")
print("\n🔍 Sample Cleaned Text:")
print(df[['text', 'cleaned_text']].head(3))

# ============================================
# STEP 3: ENCODE LABELS
# ============================================
print("\n" + "=" * 50)
print("STEP 3: Encoding Labels...")
print("=" * 50)

# Convert text labels to numbers
# phishing = 0, spam = 1, legitimate = 2
label_encoder = LabelEncoder()
df['label_encoded'] = label_encoder.fit_transform(df['label'])

print("✅ Labels encoded!")
print("Label Mapping:")
for i, label in enumerate(label_encoder.classes_):
    print(f"  {label} → {i}")

# ============================================
# STEP 4: SPLIT DATASET
# ============================================
print("\n" + "=" * 50)
print("STEP 4: Splitting Dataset...")
print("=" * 50)

X = df['cleaned_text']
y = df['label_encoded']

# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"✅ Dataset split completed!")
print(f"  Training samples: {len(X_train)}")
print(f"  Testing samples:  {len(X_test)}")

# ============================================
# STEP 5: TF-IDF VECTORIZATION
# ============================================
print("\n" + "=" * 50)
print("STEP 5: Converting Text to TF-IDF Features...")
print("=" * 50)

# TF-IDF converts text to numerical vectors
tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,  # Use top 5000 words
    ngram_range=(1, 2)  # Use single words and pairs
)

# Fit on training data and transform
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

print(f"✅ TF-IDF vectorization completed!")
print(f"  Feature matrix shape: {X_train_tfidf.shape}")

# ============================================
# STEP 6: TRAIN NAIVE BAYES MODEL
# ============================================
print("\n" + "=" * 50)
print("STEP 6: Training Naive Bayes Model...")
print("=" * 50)

nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

# Predict
nb_predictions = nb_model.predict(X_test_tfidf)
nb_accuracy = accuracy_score(y_test, nb_predictions)

print(f"✅ Naive Bayes Training Complete!")
print(f"📊 Naive Bayes Accuracy: {nb_accuracy * 100:.2f}%")
print("\n📋 Classification Report:")
print(classification_report(
    y_test, nb_predictions, 
    target_names=label_encoder.classes_
))

# ============================================
# STEP 7: TRAIN LOGISTIC REGRESSION MODEL
# ============================================
print("\n" + "=" * 50)
print("STEP 7: Training Logistic Regression Model...")
print("=" * 50)

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_tfidf, y_train)

# Predict
lr_predictions = lr_model.predict(X_test_tfidf)
lr_accuracy = accuracy_score(y_test, lr_predictions)

print(f"✅ Logistic Regression Training Complete!")
print(f"📊 Logistic Regression Accuracy: {lr_accuracy * 100:.2f}%")
print("\n📋 Classification Report:")
print(classification_report(
    y_test, lr_predictions, 
    target_names=label_encoder.classes_
))

# ============================================
# STEP 8: COMPARE MODELS
# ============================================
print("\n" + "=" * 50)
print("STEP 8: Model Comparison")
print("=" * 50)
print(f"  Naive Bayes Accuracy:        {nb_accuracy * 100:.2f}%")
print(f"  Logistic Regression Accuracy: {lr_accuracy * 100:.2f}%")

# Select best model
if lr_accuracy >= nb_accuracy:
    best_model = lr_model
    best_model_name = "Logistic Regression"
else:
    best_model = nb_model
    best_model_name = "Naive Bayes"
    
print(f"\n🏆 Best Model: {best_model_name}")

# ============================================
# STEP 9: SAVE MODELS
# ============================================
print("\n" + "=" * 50)
print("STEP 9: Saving Models...")
print("=" * 50)

# Create models directory
os.makedirs('models', exist_ok=True)

# Save all models and tools
joblib.dump(nb_model, 'models/naive_bayes_model.pkl')
joblib.dump(lr_model, 'models/logistic_regression_model.pkl')
joblib.dump(tfidf_vectorizer, 'models/tfidf_vectorizer.pkl')
joblib.dump(label_encoder, 'models/label_encoder.pkl')

print("✅ All models saved!")
print("  📁 models/naive_bayes_model.pkl")
print("  📁 models/logistic_regression_model.pkl")
print("  📁 models/tfidf_vectorizer.pkl")
print("  📁 models/label_encoder.pkl")

# ============================================
# STEP 10: GENERATE CHARTS
# ============================================
print("\n" + "=" * 50)
print("STEP 10: Generating Charts...")
print("=" * 50)

# Chart 1: Model Accuracy Comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Accuracy Bar Chart
models = ['Naive Bayes', 'Logistic Regression']
accuracies = [nb_accuracy * 100, lr_accuracy * 100]
colors = ['#FF6B6B', '#4ECDC4']

axes[0].bar(models, accuracies, color=colors, width=0.4)
axes[0].set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Accuracy (%)')
axes[0].set_ylim([0, 100])
for i, (model, acc) in enumerate(zip(models, accuracies)):
    axes[0].text(i, acc + 1, f'{acc:.1f}%', ha='center', fontweight='bold')

# Label Distribution Pie Chart
label_counts = df['label'].value_counts()
axes[1].pie(
    label_counts.values,
    labels=label_counts.index,
    autopct='%1.1f%%',
    colors=['#FF6B6B', '#FFD93D', '#6BCB77'],
    startangle=90
)
axes[1].set_title('Email Label Distribution', fontsize=14, fontweight='bold')

# Confusion Matrix for Best Model
if best_model_name == "Logistic Regression":
    cm = confusion_matrix(y_test, lr_predictions)
else:
    cm = confusion_matrix(y_test, nb_predictions)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_,
    ax=axes[2]
)
axes[2].set_title(f'Confusion Matrix\n({best_model_name})', 
                   fontsize=14, fontweight='bold')
axes[2].set_ylabel('Actual')
axes[2].set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('models/model_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Charts saved to models/model_results.png")

print("\n" + "=" * 50)
print("✅ TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 50)