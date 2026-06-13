# SMS Spam Detection System

A complete end-to-end machine learning project that detects whether an SMS message is **spam** or **ham** using Python, scikit-learn, NLTK, and Streamlit.

## Features

- Multinomial Naive Bayes classifier for spam detection
- TF-IDF feature extraction with unigram and bigram features
- Text preprocessing: lowercasing, tokenization, stopword removal, and stemming
- Dataset loading from the UCI SMS Spam Collection with an offline fallback sample
- Train-test split, hyperparameter tuning, evaluation, and model persistence
- Saved model artifacts using Pickle
- Professional Streamlit interface with custom CSS
- Dark/light mode toggle
- Real-time SMS prediction with confidence score
- Color-coded prediction result
- Sample message testing
- Model performance dashboard
- Data insight charts and dataset preview

## Dataset

The training pipeline tries to download the public **SMS Spam Collection Dataset** from the UCI Machine Learning Repository. If the download is unavailable, the project creates a compact fallback dataset so the pipeline remains runnable offline.

Expected dataset format:

```text
label,message
ham,Hey are we still meeting today?
spam,Congratulations! You won a free prize.
```

## Project Structure

```text
SMS-Spam-Detection/
├── app.py
├── train_model.py
├── preprocess.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── spam.csv
├── models/
│   ├── model.pkl
│   ├── vectorizer.pkl
│   ├── metrics.pkl
│   └── pipeline.pkl
├── assets/
│   ├── logo.png
│   └── styles.css
└── notebooks/
    └── experimentation.ipynb
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train The Model

```bash
python train_model.py
```

This command:

- Loads or downloads the dataset
- Cleans duplicate and invalid records
- Applies reusable text preprocessing
- Tunes the Naive Bayes smoothing parameter
- Evaluates accuracy, precision, recall, F1 score, confusion matrix, and classification report
- Saves artifacts to the `models/` directory

## Run The Streamlit App

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit in your browser.

## Screenshots

Add screenshots here after running the app:

- Landing and prediction page
- Model performance dashboard
- Data insights page

## Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- scikit-learn
- Streamlit
- Pickle

## Future Improvements

- Add larger production-grade datasets
- Compare Naive Bayes with Logistic Regression, Linear SVM, and transformer models
- Add model explainability with top spam-indicative terms
- Add experiment tracking
- Deploy to Streamlit Community Cloud
- Add automated tests and CI checks

## Academic And Portfolio Notes

This project is structured for GitHub, LinkedIn, resume, and academic demonstrations. It includes a reproducible training pipeline, modular preprocessing, persisted ML artifacts, interactive dashboards, and a professional web interface.
