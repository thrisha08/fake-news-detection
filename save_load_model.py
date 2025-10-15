import joblib
import os

def save_model(model, filepath):
    """
    Save the trained model to disk.

    Args:
        model: Trained model.
        filepath (str): Path to save the model.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")

def load_model(filepath):
    """
    Load the trained model from disk.

    Args:
        filepath (str): Path to the saved model.

    Returns:
        Loaded model.
    """
    return joblib.load(filepath)

def save_vectorizer(vectorizer, filepath):
    """
    Save the TF-IDF vectorizer to disk.

    Args:
        vectorizer: Fitted vectorizer.
        filepath (str): Path to save the vectorizer.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(vectorizer, filepath)
    print(f"Vectorizer saved to {filepath}")

def load_vectorizer(filepath):
    """
    Load the TF-IDF vectorizer from disk.

    Args:
        filepath (str): Path to the saved vectorizer.

    Returns:
        Loaded vectorizer.
    """
    return joblib.load(filepath)
