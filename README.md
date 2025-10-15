# Fake News Detection Tool

A machine learning-powered tool to classify news articles as real or fake. Users can input news text, and the system predicts its authenticity.

## Features

- **Text Classification**: Predicts whether a news article is real or fake.
- **Training & Testing**: Uses labeled datasets to train a model and evaluate accuracy.
- **User Input Interface**: Users can paste or upload news text for prediction.
- **Performance Metrics**: Shows model accuracy, precision, recall, and F1-score.
- **Optional Logging**: Store predictions in a CSV log for analysis.

## Dataset

This project uses public news datasets like the Kaggle Fake News Dataset. The dataset should be in CSV format with columns 'text' (news article) and 'label' (0 for real, 1 for fake).

Download a sample dataset from [Kaggle Fake News Dataset](https://www.kaggle.com/c/fake-news/data) and place it in the `data/` directory as `fake_news.csv`.

## Setup Instructions

1. **Clone or Download the Repository**:
   ```
   git clone <repository-url>
   cd fake-news-detection
   ```

2. **Create Virtual Environment**:
   ```
   python -m venv venv
   ```

3. **Activate Virtual Environment**:
   - On Windows: `venv\Scripts\activate`
   - On macOS/Linux: `source venv/bin/activate`

4. **Install Dependencies**:
   ```
   pip install -r requirements.txt
   ```

5. **Prepare Dataset**:
   - Place your dataset CSV in `data/fake_news.csv`.

6. **Train the Model**:
   ```
   python model_training.py
   ```
   This will train the model, evaluate it, and save the model and vectorizer to `models/`.

7. **Run the Streamlit App**:
   ```
   streamlit run app.py
   ```
   Open the provided URL in your browser to use the tool.

## Usage

- Enter news text in the text area.
- Click "Predict" to get the result (Real/Fake) with confidence score.

## Project Structure

- `data_loader.py`: Loads and preprocesses the dataset.
- `feature_extraction.py`: Creates TF-IDF features.
- `model_training.py`: Trains the classifier and evaluates performance.
- `predict.py`: Predicts on new text.
- `save_load_model.py`: Saves and loads model/vectorizer.
- `app.py`: Streamlit web interface.
- `requirements.txt`: Python dependencies.
- `README.md`: This file.

## Tech Stack

- **Backend/ML**: Python, scikit-learn, NLTK
- **Data Handling**: pandas, NumPy
- **Frontend**: Streamlit

## Deployment

- **Streamlit Share**: Upload the repository to GitHub, then deploy via Streamlit Share.
- **Heroku/Flask**: Convert to Flask app for deployment.

## Contributing

Feel free to open issues or submit pull requests.

## License

MIT License
