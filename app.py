
import os
import re
import html
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import nltk

from gensim.models import Word2Vec
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from tensorflow.keras.models import load_model


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AeroNLP - Airline Complaint Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM CSS - FIXED TEXT VISIBILITY
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* GLOBAL FONT AND BACKGROUND */

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #f5f7fb;
}

/* MAIN CONTENT TEXT COLORS */

[data-testid="stAppViewContainer"] {
    background-color: #f5f7fb;
}

[data-testid="stMain"] {
    background-color: #f5f7fb;
}

[data-testid="stMain"] p,
[data-testid="stMain"] span,
[data-testid="stMain"] label,
[data-testid="stMain"] li,
[data-testid="stMain"] div,
[data-testid="stMain"] small {
    color: #263449;
}

/* HEADINGS */

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color: #14213d !important;
    font-weight: 750;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101c3a 0%, #1c3159 100%);
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #ffffff !important;
}

/* SIDEBAR RADIO BUTTONS */

[data-testid="stSidebar"] [role="radiogroup"] label {
    color: #ffffff !important;
}

[data-testid="stSidebar"] [role="radiogroup"] p {
    color: #ffffff !important;
}

/* TITLES */

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #14213d !important;
    margin-bottom: 5px;
}

.subtitle {
    color: #52627a !important;
    font-size: 15px;
    margin-bottom: 25px;
}

/* SECTION TITLES */

.section-title {
    font-size: 22px;
    font-weight: 750;
    color: #172554 !important;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* METRIC CARDS */

.metric-card {
    background: #ffffff;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #dce4ef;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
    min-height: 115px;
}

.metric-label {
    color: #52627a !important;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #172554 !important;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

/* INFO CARDS */

.info-card {
    background: #ffffff;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dce4ef;
    margin-bottom: 15px;
    min-height: 125px;
    text-align: center;
}

.info-card h2 {
    color: #172554 !important;
}

.info-card b {
    color: #172554 !important;
}

/* RESULT CARD */

.result-card {
    background: #ffffff;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #dce4ef;
    margin-top: 15px;
}

.result-category {
    color: #172554 !important;
    font-size: 27px;
    font-weight: 800;
}

.result-confidence {
    color: #087f5b !important;
    font-size: 19px;
    font-weight: 700;
}

/* BUTTONS */

div.stButton > button {
    background: #1d4ed8 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 650;
}

div.stButton > button p {
    color: #ffffff !important;
}

div.stButton > button:hover {
    background: #1e40af !important;
    color: #ffffff !important;
}

/* DOWNLOAD BUTTON */

div.stDownloadButton > button {
    background: #0f766e !important;
    color: #ffffff !important;
    border-radius: 9px;
}

div.stDownloadButton > button p {
    color: #ffffff !important;
}

/* INPUTS */

[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input {
    color: #172554 !important;
    background-color: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
}

[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background-color: #ffffff;
}

[data-testid="stSelectbox"] div[data-baseweb="select"] * {
    color: #172554 !important;
}

/* DATAFRAMES */

[data-testid="stDataFrame"] {
    background-color: #ffffff;
}

/* EXPANDERS */

[data-testid="stExpander"] {
    background-color: #ffffff;
    border: 1px solid #dce4ef;
    border-radius: 10px;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary span {
    color: #172554 !important;
}

/* ALERTS */

[data-testid="stAlert"] p {
    color: #263449 !important;
}

/* DIVIDER */

hr {
    border-color: #dce4ef;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #52627a !important;
    padding: 15px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. PATH CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(
    BASE_DIR,
    "airline_complaint_model_Word2Vec"
)


# =========================================================
# 4. NLTK DOWNLOADS
# =========================================================

@st.cache_resource
def download_nltk_resources():

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)

    return True


download_nltk_resources()


# =========================================================
# 5. LOAD TRAINED MODELS
# =========================================================

@st.cache_resource
def load_trained_models():

    ann_model = load_model(
        os.path.join(
            MODEL_DIR,
            "fixed_ann_model.keras"
        ),
        compile=False
    )

    word2vec_model = Word2Vec.load(
        os.path.join(
            MODEL_DIR,
            "word2vec.model"
        )
    )

    scaler = joblib.load(
        os.path.join(
            MODEL_DIR,
            "scaler.pkl"
        )
    )

    label_encoder = joblib.load(
        os.path.join(
            MODEL_DIR,
            "label_encoder.pkl"
        )
    )

    return (
        ann_model,
        word2vec_model,
        scaler,
        label_encoder
    )


# =========================================================
# 6. LOAD MODELS WITH ERROR HANDLING
# =========================================================

try:

    with st.spinner("Loading trained AI models..."):

        (
            ann_model,
            word2vec_model,
            scaler,
            label_encoder
        ) = load_trained_models()

    models_loaded = True

except Exception as e:

    models_loaded = False

    st.error("Unable to load the trained models.")

    st.exception(e)

    st.stop()


# =========================================================
# 7. TEXT PREPROCESSING
# =========================================================

stop_words = set(stopwords.words("english"))

# Preserve negation words.

negation_words = {
    "no",
    "nor",
    "not",
    "never",
    "dont",
    "cant",
    "cannot"
}

stop_words = stop_words - negation_words


def clean_text(text):

    text = str(text).lower()

    text = html.unescape(text)

    text = re.sub(
        r'\bamp\b',
        'and',
        text
    )

    text = re.sub(
        r'http\S+|www\S+',
        '',
        text
    )

    text = re.sub(
        r'@\w+',
        '',
        text
    )

    text = re.sub(
        r'\d+',
        '',
        text
    )

    text = re.sub(
        r'[^a-z\s]',
        ' ',
        text
    )

    text = re.sub(
        r'\s+',
        ' ',
        text
    ).strip()

    return text


def preprocess_text(text):

    cleaned_text = clean_text(text)

    tokens = word_tokenize(cleaned_text)

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    return tokens


# =========================================================
# 8. WORD2VEC SENTENCE VECTOR
# =========================================================

def get_sentence_vector(tokens):

    vectors = [
        word2vec_model.wv[word]
        for word in tokens
        if word in word2vec_model.wv
    ]

    if len(vectors) == 0:

        return np.zeros(
            word2vec_model.vector_size
        )

    return np.mean(
        vectors,
        axis=0
    )


# =========================================================
# 9. PREDICTION FUNCTION
# =========================================================

def predict_complaint(complaint):

    tokens = preprocess_text(complaint)

    if len(tokens) == 0:
        raise ValueError(
            "No valid words found after text preprocessing."
        )

    sentence_vector = get_sentence_vector(tokens)

    sentence_vector = sentence_vector.reshape(1, -1)

    scaled_vector = scaler.transform(
        sentence_vector
    )

    predictions = ann_model.predict(
        scaled_vector,
        verbose=0
    )

    probabilities = predictions[0]

    predicted_index = np.argmax(probabilities)

    predicted_category = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = probabilities[predicted_index] * 100

    probability_data = pd.DataFrame({
        "Complaint Category": label_encoder.classes_,
        "Probability": probabilities * 100
    })

    probability_data = probability_data.sort_values(
        by="Probability",
        ascending=False
    )

    return (
        predicted_category,
        confidence,
        probability_data,
        tokens
    )


# =========================================================
# 10. SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# =========================================================
# 11. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("# ✈️ Airline AI")

    st.markdown("### Complaint Intelligence")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Complaint Classifier",
            "Prediction History",
            "About Project"
        ]
    )

    st.markdown("---")

    st.markdown("### Model Information")

    st.markdown("""
    **Algorithm:** ANN

    **NLP Technique:** Word2Vec

    **Output Classes:** 5

    **Embedding Size:** 100
    """)

    st.markdown("---")

    st.caption(
        "Airline Complaint Classification | NLP + ANN"
    )


# =========================================================
# 12. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Airline Complaint Dashboard ✈️</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered airline complaint classification and analysis</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        ("Model", "ANN"),
        ("NLP Technique", "Word2Vec"),
        ("Output Categories", "5"),
        ("Test Accuracy", "76.71%")
    ]

    for col, (label, value) in zip(
        [col1, col2, col3, col4],
        metrics
    ):

        with col:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div class="section-title">Project Overview</div>',
        unsafe_allow_html=True
    )

    st.write("""
    This project uses Natural Language Processing and an
    Artificial Neural Network to automatically classify
    airline customer complaints.

    Customers can enter their complaint as natural language.
    The system processes the text, generates Word2Vec sentence
    embeddings, and predicts the most relevant complaint category.
    """)

    st.markdown(
        '<div class="section-title">Complaint Categories</div>',
        unsafe_allow_html=True
    )

    categories = [
        ("🛫", "Bad Flight"),
        ("❌", "Cancelled Flight"),
        ("🎧", "Customer Service Issue"),
        ("⏰", "Late Flight"),
        ("🧳", "Lost Luggage")
    ]

    category_cols = st.columns(5)

    for col, (emoji, category) in zip(
        category_cols,
        categories
    ):

        with col:

            st.markdown(
                f"""
                <div class="info-card">
                    <h2>{emoji}</h2>
                    <b>{category}</b>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div class="section-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    performance = pd.DataFrame({
        "Metric": [
            "Test Accuracy",
            "Weighted F1 Score",
            "Macro F1 Score"
        ],
        "Score": [
            0.7671,
            0.76,
            0.72
        ]
    })

    st.bar_chart(
        performance.set_index("Metric")
    )

    st.info(
        "Go to Complaint Classifier to test the trained model "
        "with your own airline complaints."
    )


# =========================================================
# 13. COMPLAINT CLASSIFIER
# =========================================================

elif page == "Complaint Classifier":

    st.markdown(
        '<div class="main-title">Complaint Classifier 🔍</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Enter an airline complaint and let the AI model classify it.</div>',
        unsafe_allow_html=True
    )

    sample_complaints = {
        "Select a sample complaint": "",

        "Delayed flight": (
            "My flight was delayed for several hours "
            "and nobody informed us."
        ),

        "Lost luggage": (
            "The airline lost my luggage and I cannot find it."
        ),

        "Customer service": (
            "Customer support never responds to my refund requests."
        ),

        "Cancelled flight": (
            "My flight was cancelled without any prior notice."
        ),

        "Bad flight experience": (
            "The flight experience was terrible and the "
            "service was very disappointing."
        )
    }

    selected_sample = st.selectbox(
        "Try a sample complaint",
        list(sample_complaints.keys())
    )

    complaint = st.text_area(
        "Enter your complaint",
        value=sample_complaints[selected_sample],
        height=150,
        placeholder="Example: My flight was delayed and the airline did not provide any updates..."
    )

    col1, col2 = st.columns(2)

    with col1:

        predict_button = st.button(
            "🔍 Predict Complaint",
            use_container_width=True
        )

    with col2:

        clear_button = st.button(
            "Clear Result",
            use_container_width=True
        )

    if clear_button:

        st.session_state.last_prediction = None

        st.rerun()

    if predict_button:

        if not complaint.strip():

            st.warning(
                "Please enter a complaint before predicting."
            )

        else:

            try:

                with st.spinner("Analyzing your complaint..."):

                    (
                        category,
                        confidence,
                        probability_data,
                        tokens
                    ) = predict_complaint(complaint)

                result = {
                    "Complaint": complaint,
                    "Category": category,
                    "Confidence": confidence,
                    "Probabilities": probability_data,
                    "Tokens": tokens
                }

                st.session_state.last_prediction = result

                st.session_state.history.append({
                    "Complaint": complaint,
                    "Predicted Category": category,
                    "Confidence": round(confidence, 2)
                })

            except Exception as e:

                st.error("Prediction failed.")

                st.exception(e)

    # DISPLAY PREDICTION RESULT

    if st.session_state.last_prediction is not None:

        result = st.session_state.last_prediction

        st.markdown("---")

        st.markdown(
            '<div class="section-title">Prediction Result</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-card">
                <div class="metric-label">PREDICTED COMPLAINT CATEGORY</div>
                <div class="result-category">{html.escape(str(result["Category"]))}</div>
                <br>
                <div class="result-confidence">
                    Confidence: {result["Confidence"]:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">Prediction Probability</div>',
            unsafe_allow_html=True
        )

        chart_data = result["Probabilities"].set_index(
            "Complaint Category"
        )

        st.bar_chart(
            chart_data["Probability"]
        )

        st.markdown(
            '<div class="section-title">Detailed Probability Scores</div>',
            unsafe_allow_html=True
        )

        display_data = result["Probabilities"].copy()

        display_data["Probability"] = (
            display_data["Probability"].map(
                lambda x: f"{x:.2f}%"
            )
        )

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )

        with st.expander("View Text Preprocessing Details"):

            st.write("Original Complaint:")
            st.write(result["Complaint"])

            st.write("Processed Tokens:")
            st.write(result["Tokens"])

            st.write("Number of Tokens:")
            st.write(len(result["Tokens"]))


# =========================================================
# 14. PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    st.markdown(
        '<div class="main-title">Prediction History 📊</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Review the complaints classified during this session.</div>',
        unsafe_allow_html=True
    )

    if len(st.session_state.history) == 0:

        st.info(
            "No predictions yet. Go to Complaint Classifier "
            "and analyze a complaint."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total Predictions",
                len(history_df)
            )

        with col2:

            st.metric(
                "Average Confidence",
                f'{history_df["Confidence"].mean():.2f}%'
            )

        st.markdown(
            '<div class="section-title">Prediction Records</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown(
            '<div class="section-title">Category Distribution</div>',
            unsafe_allow_html=True
        )

        category_counts = (
            history_df["Predicted Category"]
            .value_counts()
        )

        st.bar_chart(category_counts)

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction History",
            data=csv_data,
            file_name="airline_complaint_predictions.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.history = []

            st.session_state.last_prediction = None

            st.rerun()


# =========================================================
# 15. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About the Project ℹ️</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Understanding the technology behind the Airline Complaint Classification System.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Project Objective</div>',
        unsafe_allow_html=True
    )

    st.write("""
    The objective of this project is to automatically classify
    airline customer complaints into predefined categories
    using Natural Language Processing and Artificial Neural Networks.

    This system helps organize customer feedback and identify
    the type of issue reported by passengers.
    """)

    st.markdown(
        '<div class="section-title">Technologies Used</div>',
        unsafe_allow_html=True
    )

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Natural Language Processing",
            "Word2Vec",
            "Artificial Neural Network",
            "TensorFlow / Keras",
            "Scikit-learn",
            "Streamlit"
        ],

        "Purpose": [
            "Programming language",
            "Text preprocessing and tokenization",
            "Word embeddings and sentence representation",
            "Complaint classification",
            "ANN model development and prediction",
            "Feature scaling and label encoding",
            "Interactive web application"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    # PROJECT WORKFLOW - NATIVE STREAMLIT COMPONENTS

    st.markdown(
        '<div class="section-title">Project Workflow</div>',
        unsafe_allow_html=True
    )

    workflow = [
        (
            "Complaint Input",
            "User enters an airline complaint in natural language."
        ),

        (
            "Text Cleaning",
            "Removes URLs, mentions, numbers, special characters, and unnecessary spaces."
        ),

        (
            "Tokenization",
            "Converts the cleaned sentence into individual words."
        ),

        (
            "Stopword Removal",
            "Removes common English stopwords while preserving negation words."
        ),

        (
            "Word2Vec Embedding",
            "Converts words into numerical vectors using the trained Word2Vec model."
        ),

        (
            "Sentence Vector",
            "Calculates the mean of available word vectors to represent the complaint."
        ),

        (
            "Feature Scaling",
            "Transforms the sentence vector using the saved StandardScaler."
        ),

        (
            "ANN Classification",
            "The trained Artificial Neural Network predicts probabilities for five categories."
        ),

        (
            "Final Prediction",
            "Displays the predicted complaint category and its confidence score."
        )
    ]

    for i, (title, description) in enumerate(workflow, start=1):

        with st.container(border=True):

            col1, col2 = st.columns([1, 12])

            with col1:

                st.markdown(f"### {i}")

            with col2:

                st.markdown(f"**{title}**")

                st.write(description)

    # ANN ARCHITECTURE

    st.markdown(
        '<div class="section-title">ANN Architecture</div>',
        unsafe_allow_html=True
    )

    architecture = pd.DataFrame({
        "Layer": [
            "Input",
            "Dense",
            "Batch Normalization",
            "Dropout",
            "Dense",
            "Dropout",
            "Output"
        ],

        "Configuration": [
            "100 features",
            "128 neurons, ReLU",
            "Normalization",
            "0.3",
            "64 neurons, ReLU",
            "0.2",
            "5 neurons, Softmax"
        ]
    })

    st.dataframe(
        architecture,
        use_container_width=True,
        hide_index=True
    )

    # MODEL EVALUATION

    st.markdown(
        '<div class="section-title">Model Evaluation</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "76.71%")
    col2.metric("Weighted F1", "0.76")
    col3.metric("Macro F1", "0.72")

    st.success(
        "The application uses the saved, trained ANN model "
        "and Word2Vec embeddings for complaint classification."
    )


# =========================================================
# 16. FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        AeroNLP - Airline Complaint Intelligence<br>
        Built using Python, NLP, Word2Vec, ANN and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)

