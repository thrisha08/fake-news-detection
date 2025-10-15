from sklearn.feature_extraction.text import TfidfVectorizer

def create_tfidf_vectorizer(X_train):
    """
    Create and fit a TF-IDF vectorizer on the training data.

    Args:
        X_train (pd.Series): Training text data.

    Returns:
        TfidfVectorizer: Fitted vectorizer.
    """
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    vectorizer.fit(X_train)
    return vectorizer

def transform_data(vectorizer, X):
    """
    Transform text data using the fitted TF-IDF vectorizer.

    Args:
        vectorizer (TfidfVectorizer): Fitted vectorizer.
        X (pd.Series): Text data to transform.

    Returns:
        sparse matrix: Transformed features.
    """
    return vectorizer.transform(X)

if __name__ == "__main__":
    # Example usage (assuming data_loader is run first)
    from data_loader import load_and_preprocess_data

    X_train, X_test, y_train, y_test = load_and_preprocess_data('data/fake_news.csv')
    vectorizer = create_tfidf_vectorizer(X_train)
    X_train_tfidf = transform_data(vectorizer, X_train)
    X_test_tfidf = transform_data(vectorizer, X_test)
    print("TF-IDF features created.")
    print(f"Training features shape: {X_train_tfidf.shape}")
