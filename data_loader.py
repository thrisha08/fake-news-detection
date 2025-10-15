import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
import nltk

# Download NLTK data if not already downloaded
nltk.download('punkt')
nltk.download('stopwords')

def load_and_preprocess_data(filepath):
    """
    Load the fake news dataset from CSV, clean the text, and split into train/test sets.

    Args:
        filepath (str): Path to the CSV file containing 'text' and 'label' columns.

    Returns:
        X_train, X_test, y_train, y_test: Split datasets.
    """
    # Load dataset
    df = pd.read_csv(filepath)

    # Assume columns: 'text' for news text, 'label' for 0 (real) or 1 (fake)
    df['text'] = df['text'].fillna('')  # Handle missing values

    # Clean text
    df['cleaned_text'] = df['text'].apply(clean_text)

    # Split into features and labels
    X = df['cleaned_text']
    y = df['label']

    # Train-test split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, X_test, y_train, y_test

def clean_text(text):
    """
    Clean the input text by removing punctuation, stopwords, and lowercasing.

    Args:
        text (str): Input text.

    Returns:
        str: Cleaned text.
    """
    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]

    # Join back to string
    return ' '.join(tokens)

if __name__ == "__main__":
    # Example usage
    X_train, X_test, y_train, y_test = load_and_preprocess_data('data/fake_news.csv')
    print("Data loaded and preprocessed.")
    print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")
