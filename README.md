# SMS Spam Detection System

Machine learning project that detects whether an SMS message is **spam** or **ham** using Python, scikit-learn, NLTK, and Streamlit.

## Features

- Naive Bayes classifier for spam detection
- TF-IDF feature extraction with unigram and bigram features
- Text preprocessing: lowercasing, tokenization, stopword removal, and stemming/lemmatization
- Dataset Collection from Kaggle
- Train-test split, Model Training, evaluation
- Saved model artifacts using Pickle
- Professional Streamlit interface
- Real-time SMS prediction with confidence score
- Model performance dashboard
- Data insight charts and dataset preview

## Dataset

Expected dataset format:

```text
label,message
ham,Hey are we still meeting today?
spam,Congratulations! You won a free prize.
```

## Project Structure

```text
SMS-Spam-Detection/
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── spam.csv
│   └── preprocessed.csv
├── models/
│   ├── model.pkl
│   ├── vectorizer.pkl
│   ├── metrics.pkl
│   └── pipeline.pkl
├── assets/
│   ├── logo.png
│   └── styles.css
└── notebooks/
    └── analysis.ipynb
    └── preprocessing.ipynb
    └── model_training.ipynb
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run The Streamlit App

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit in your browser.

## Screenshots

<table>
  <tr>
    <td align="center">
      <h3>🚀 Landing & Prediction Page</h3>
      <img src="assets/images/landing_page.png" alt="Landing Page" width="80%">
    </td>
  </tr>
  <tr>
    <td align="center">
      <h3>📊 Model Performance Dashboard</h3>
      <img src="assets/images/dashboard.png" alt="Model Performance Dashboard" width="80%">
    </td>
  </tr>
  <tr>
    <td align="center">
      <h3>📈 Data Insights Page</h3>
      <img src="assets/images/data_insight.png" alt="Data Insights Page" width="80%">
    </td>
  </tr>
</table>

## Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- scikit-learn
- Streamlit
- Pickle

## Academic And Portfolio Notes

A comprehensive end-to-end machine learning project built for GitHub, LinkedIn, resume, and academic presentations. The project includes ML training workflow, scalable preprocessing modules, saved ML models and artifacts, interactive dashboards, and a user-friendly web interface for deployment and demonstration.
