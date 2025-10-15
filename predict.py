from save_load_model import load_model, load_vectorizer
from data_loader import clean_text

def predict_news(text, model_path='models/fake_news_model.pkl', vectorizer_path='models/tfidf_vectorizer.pkl'):
    """
    Predict if a news article is real or fake.

    Args:
        text (str): Input news text.
        model_path (str): Path to saved model.
        vectorizer_path (str): Path to saved vectorizer.

    Returns:
        tuple: (prediction_label, probability)
    """
    # Load model and vectorizer
    model = load_model(model_path)
    vectorizer = load_vectorizer(vectorizer_path)

    # Clean the input text
    cleaned_text = clean_text(text)

    # Transform to TF-IDF
    text_tfidf = vectorizer.transform([cleaned_text])

    # Predict
    prediction = model.predict(text_tfidf)[0]
    probability = model.predict_proba(text_tfidf)[0][prediction]

    # Map to labels
    label = 'Fake' if prediction == 1 else 'Real'

    return label, probability

if __name__ == "__main__":
    # Example usage
    sample_text = "This is a sample news article about politics."
    label, prob = predict_news(sample_text)
    print(f"Prediction: {label}, Confidence: {prob:.4f}")
