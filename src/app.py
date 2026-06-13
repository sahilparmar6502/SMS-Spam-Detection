import pickle
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocess import preprocess_text
from train_model import DATA_PATH, METRICS_PATH, MODEL_PATH, VECTORIZER_PATH, clean_dataset

BASE_DIR = PROJECT_ROOT
ASSETS_DIR = BASE_DIR / "assets"
STYLE_PATH = ASSETS_DIR / "styles.css"

SAMPLE_MESSAGES = {
    "Friendly reminder": "Hey, don't forget our project meeting at 4 pm today.",
    "Prize winner": "Congratulations! You won a free vacation. Claim your prize now.",
    "Delivery update": "Your package will arrive tomorrow between 9 AM and 1 PM.",
    "Account warning": "Urgent: your bank account is locked. Verify details immediately.",
}


st.set_page_config(
    page_title="SMS Spam Detection System",
    page_icon="SMS",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css() -> None:
    """Inject custom CSS into the Streamlit page."""
    if STYLE_PATH.exists():
        st.markdown(f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_artifacts() -> tuple[object, object, dict]:
    """Load the trained model, vectorizer, and metrics from disk."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts are missing. Run `python train_model.py` before launching the app."
        )

    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)

    with VECTORIZER_PATH.open("rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)

    metrics = {}
    if METRICS_PATH.exists():
        with METRICS_PATH.open("rb") as metrics_file:
            metrics = pickle.load(metrics_file)

    return model, vectorizer, metrics


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load the SMS dataset used for training."""
    if not DATA_PATH.exists():
        return pd.DataFrame(columns=["label", "message"])
    return clean_dataset(pd.read_csv(DATA_PATH, encoding="latin-1"))


def metric_card(label: str, value: str, help_text: str = "") -> None:
    """Render an animated metric card."""
    st.markdown(
        f"""
        <div class="metric-card" title="{help_text}">
            <span>{label}</span>
            <strong>{value}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )


def predict_message(message: str, model: object, vectorizer: object) -> dict:
    """Predict spam/ham label and confidence for an SMS message."""
    processed_message = preprocess_text(message)
    features = vectorizer.transform([message])
    prediction = model.predict(features)[0]

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        class_index = list(model.classes_).index(prediction)
        confidence = float(probabilities[class_index])
        spam_probability = float(probabilities[list(model.classes_).index("spam")])
    else:
        confidence = 0.0
        spam_probability = 0.0

    return {
        "prediction": prediction,
        "confidence": confidence,
        "spam_probability": spam_probability,
        "processed_message": processed_message,
    }


def render_sidebar() -> str:
    """Render sidebar controls and return navigation choices."""
    with st.sidebar:
        st.image(str(ASSETS_DIR / "logo.png"), width=86)
        st.markdown("## SMS Spam Detection")
        page = st.radio(
            "Navigate",
            ["Predict", "Dashboard", "Data Insights", "About"],
            label_visibility="collapsed",
        )
        # dark_mode = st.toggle("Dark mode", value=True)
        st.markdown("---")
        st.caption("Built with Python, scikit-learn, NLTK, and Streamlit.")
    return page


def render_hero(metrics: dict) -> None:
    """Render the landing hero area."""
    st.markdown(
        """
        <section class="hero">
            <div>
                <p class="eyebrow">Machine Learning Portfolio Project</p>
                <h1>SMS Spam Detection System</h1>
                <p class="hero-copy">
                    Detect suspicious text messages in real time with a TF-IDF powered
                    Multinomial Naive Bayes classifier.
                </p>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(4)
    metric_values = [
        ("Accuracy", metrics.get("accuracy", 0), "Overall correct predictions"),
        ("Precision", metrics.get("precision", 0), "How many predicted spam messages were spam"),
        ("Recall", metrics.get("recall", 0), "How many spam messages were found"),
        ("F1 Score", metrics.get("f1_score", 0), "Balance between precision and recall"),
    ]
    for col, (label, value, help_text) in zip(cols, metric_values):
        with col:
            metric_card(label, f"{value:.2%}" if isinstance(value, float) else "N/A", help_text)


def render_prediction_page(model: object, vectorizer: object, metrics: dict) -> None:
    """Render real-time prediction experience."""
    render_hero(metrics)

    left, right = st.columns([1.35, 0.65], gap="large")
    with left:
        st.subheader("Real-Time SMS Prediction")
        selected_sample = st.selectbox("Try a sample message", ["Custom"] + list(SAMPLE_MESSAGES))
        default_text = "" if selected_sample == "Custom" else SAMPLE_MESSAGES[selected_sample]
        message = st.text_area(
            "Message",
            value=default_text,
            height=150,
            placeholder="Paste or type an SMS message here...",
        )

        if st.button("Analyze Message", type="primary", use_container_width=True):
            if not message.strip():
                st.warning("Please enter a message before analyzing.")
            else:
                result = predict_message(message, model, vectorizer)
                is_spam = result["prediction"] == "spam"
                result_class = "spam-result" if is_spam else "ham-result"
                label = "Spam Detected" if is_spam else "Looks Safe"
                confidence = result["confidence"]

                st.markdown(
                    f"""
                    <div class="prediction-result {result_class}">
                        <span>{label}</span>
                        <strong>{confidence:.2%} confidence</strong>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(result["spam_probability"], text=f"Spam probability: {result['spam_probability']:.2%}")
                with st.expander("Preprocessed text"):
                    st.code(result["processed_message"] or "(empty after preprocessing)")

    with right:
        st.subheader("Sample Testing")
        for title, sample in SAMPLE_MESSAGES.items():
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(sample)
                preview = predict_message(sample, model, vectorizer)
                badge_class = "badge-spam" if preview["prediction"] == "spam" else "badge-ham"
                st.markdown(
                    f'<span class="pill {badge_class}">{preview["prediction"].upper()} · '
                    f'{preview["confidence"]:.0%}</span>',
                    unsafe_allow_html=True,
                )


def render_dashboard(metrics: dict) -> None:
    """Render model performance dashboard."""
    st.title("Model Performance Dashboard")

    cols = st.columns(4)
    for col, key in zip(cols, ["accuracy", "precision", "recall", "f1_score"]):
        with col:
            metric_card(key.title(), f"{metrics.get(key, 0):.2%}")

    st.subheader("Confusion Matrix")
    confusion = metrics.get("confusion_matrix")
    labels = metrics.get("labels", ["ham", "spam"])
    if confusion is not None:
        matrix_df = pd.DataFrame(confusion, index=[f"Actual {label}" for label in labels], columns=[f"Pred {label}" for label in labels])
        st.dataframe(matrix_df, use_container_width=True)
        st.bar_chart(matrix_df)

    st.subheader("Classification Report")
    report = metrics.get("classification_report", {})
    if report:
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df, use_container_width=True)


def render_data_insights(df: pd.DataFrame) -> None:
    """Render dataset EDA and visualizations."""
    st.title("Data Insights")
    if df.empty:
        st.warning("Dataset not found. Run `python train_model.py` to create or download it.")
        return

    insight_df = df.copy()
    insight_df["message_length"] = insight_df["message"].str.len()
    insight_df["word_count"] = insight_df["message"].str.split().str.len()

    cols = st.columns(4)
    values = [
        ("Messages", f"{len(insight_df):,}"),
        ("Spam Rate", f"{(insight_df['label'].eq('spam').mean()):.2%}"),
        ("Avg Length", f"{insight_df['message_length'].mean():.0f} chars"),
        ("Duplicates", f"{df.duplicated('message').sum():,}"),
    ]
    for col, (label, value) in zip(cols, values):
        with col:
            metric_card(label, value)

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Spam vs Ham Distribution")
        st.bar_chart(insight_df["label"].value_counts())
    with right:
        st.subheader("Average Message Length")
        st.bar_chart(insight_df.groupby("label")["message_length"].mean())

    st.subheader("Dataset Preview")
    st.dataframe(insight_df.head(20), use_container_width=True)


def render_about() -> None:
    """Render project summary page."""
    st.title("About This Project")
    st.markdown(
        """
        This project implements a complete SMS spam detection workflow:
        data loading, EDA, text cleaning, tokenization, stopword removal, stemming,
        TF-IDF feature extraction, Multinomial Naive Bayes training, tuning,
        evaluation, model persistence, and an interactive Streamlit interface.
        """
    )
    st.markdown("**Primary algorithm:** Multinomial Naive Bayes")
    st.markdown("**Feature extraction:** TF-IDF with unigrams and bigrams")


def main() -> None:
    """Streamlit entry point."""
    load_css()
    page= render_sidebar()


    try:
        model, vectorizer, metrics = load_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Could not load model artifacts: {exc}")
        st.stop()

    df = load_dataset()

    if page == "Predict":
        render_prediction_page(model, vectorizer, metrics)
    elif page == "Dashboard":
        render_dashboard(metrics)
    elif page == "Data Insights":
        render_data_insights(df)
    else:
        render_about()

    st.markdown("</main>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
