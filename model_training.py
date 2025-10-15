from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from data_loader import load_and_preprocess_data
from feature_extraction import create_tfidf_vectorizer, transform_data
from save_load_model import save_model, save_vectorizer

def train_model(X_train_tfidf, y_train):
    """
    Train a Logistic Regression classifier on the TF-IDF features.

    Args:
        X_train_tfidf: Training features.
        y_train: Training labels.

    Returns:
        Trained model.
    """
    model = LogisticRegression(random_state=42)
    model.fit(X_train_tfidf, y_train)
    return model

def evaluate_model(model, X_test_tfidf, y_test):
    """
    Evaluate the model on test data and print metrics.

    Args:
        model: Trained model.
        X_test_tfidf: Test features.
        y_test: Test labels.
    """
    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")

if __name__ == "__main__":
    # Load and preprocess data
    X_train, X_test, y_train, y_test = load_and_preprocess_data('fake-news-detection/data/fake_news.csv')

    # Create TF-IDF features
    vectorizer = create_tfidf_vectorizer(X_train)
    X_train_tfidf = transform_data(vectorizer, X_train)
    X_test_tfidf = transform_data(vectorizer, X_test)

    # Train model
    model = train_model(X_train_tfidf, y_train)

    # Evaluate
    evaluate_model(model, X_test_tfidf, y_test)

    # Save model and vectorizer
    save_model(model, 'models/fake_news_model.pkl')
    save_vectorizer(vectorizer, 'models/tfidf_vectorizer.pkl')
    print("Model and vectorizer saved.")
