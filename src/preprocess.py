# ============================================
# FILE: src/preprocess.py
# PURPOSE: Clean and preprocess email text
# ============================================

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

def preprocess_text(text):
    """
    This function cleans the email text by:
    1. Converting to lowercase
    2. Removing punctuation
    3. Removing numbers
    4. Removing stopwords
    5. Tokenizing
    """
    
    # Step 1: Convert to lowercase
    text = text.lower()
    
    # Step 2: Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Step 3: Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Step 4: Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Step 5: Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Step 6: Remove extra spaces
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    
    # Step 7: Tokenize (split into words)
    tokens = word_tokenize(text)
    
    # Step 8: Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Step 9: Join tokens back into string
    cleaned_text = ' '.join(tokens)
    
    return cleaned_text


# Test the function
if __name__ == "__main__":
    sample_email = "Congratulations! You have WON $1000! Click here: http://fake.com"
    print("Original:", sample_email)
    print("Cleaned:", preprocess_text(sample_email))