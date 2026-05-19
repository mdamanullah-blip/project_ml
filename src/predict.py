# ============================================
# FILE: src/predict.py
# PURPOSE: Load model and predict new emails
# ============================================

import joblib
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import preprocess_text

def load_models():
    """Load all saved models and tools"""
    try:
        nb_model = joblib.load('models/naive_bayes_model.pkl')
        lr_model = joblib.load('models/logistic_regression_model.pkl')
        tfidf_vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        label_encoder = joblib.load('models/label_encoder.pkl')
        return nb_model, lr_model, tfidf_vectorizer, label_encoder
    except FileNotFoundError:
        print("❌ Models not found! Please run train_model.py first.")
        return None, None, None, None


def predict_email(email_text, model_choice='lr'):
    """
    Predict if an email is phishing, spam, or legitimate
    
    Parameters:
    - email_text: The email content to classify
    - model_choice: 'lr' for Logistic Regression, 'nb' for Naive Bayes
    
    Returns:
    - prediction: Label (phishing/spam/legitimate)
    - confidence: Confidence percentage
    - probabilities: All class probabilities
    """
    
    # Load models
    nb_model, lr_model, tfidf_vectorizer, label_encoder = load_models()
    
    if nb_model is None:
        return None, None, None
    
    # Select model
    if model_choice == 'lr':
        model = lr_model
        model_name = "Logistic Regression"
    else:
        model = nb_model
        model_name = "Naive Bayes"
    
    # Preprocess the email text
    cleaned_text = preprocess_text(email_text)
    
    # Convert to TF-IDF features
    text_tfidf = tfidf_vectorizer.transform([cleaned_text])
    
    # Get prediction
    prediction_encoded = model.predict(text_tfidf)[0]
    prediction_label = label_encoder.inverse_transform([prediction_encoded])[0]
    
    # Get probabilities (confidence)
    probabilities = model.predict_proba(text_tfidf)[0]
    confidence = max(probabilities) * 100
    
    # Create probability dictionary
    prob_dict = {}
    for i, label in enumerate(label_encoder.classes_):
        prob_dict[label] = round(probabilities[i] * 100, 2)
    
    return prediction_label, confidence, prob_dict


# ============================================
# TEST PREDICTIONS
# ============================================
if __name__ == "__main__":
    
    # Test emails
    test_emails = [
        {
            "text": "Congratulations! You won $10,000! Click here to claim: http://fake.com",
            "expected": "phishing"
        },
        {
            "text": "Hi John, please find the meeting agenda attached for tomorrow.",
            "expected": "legitimate"
        },
        {
            "text": "Make money fast! Work from home and earn $5000 per week!",
            "expected": "spam"
        }
    ]
    
    print("=" * 60)
    print("📧 PHISHING EMAIL CLASSIFIER - PREDICTION TEST")
    print("=" * 60)
    
    for i, email in enumerate(test_emails, 1):
        print(f"\n📩 Test Email {i}:")
        print(f"   Text: {email['text'][:60]}...")
        print(f"   Expected: {email['expected']}")
        
        prediction, confidence, probs = predict_email(email['text'])
        
        if prediction:
            print(f"   Predicted: {prediction.upper()}")
            print(f"   Confidence: {confidence:.2f}%")
            print(f"   Probabilities: {probs}")
            
            # Show result indicator
            if prediction == 'phishing':
                print(f"   ⚠️  WARNING: This is a PHISHING email!")
            elif prediction == 'spam':
                print(f"   🚫 This is a SPAM email!")
            else:
                print(f"   ✅ This email appears LEGITIMATE!")