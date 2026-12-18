# Email/SMS Spam Detection

A machine learning web application that classifies emails and SMS messages as **Spam** or **Not Spam** using Natural Language Processing (NLP), TF-IDF vectorization, and a Multinomial Naive Bayes classifier, served through an interactive [Streamlit](https://streamlit.io/) interface.

## Features

- **Text Preprocessing Pipeline**: Lowercasing, tokenization (`nltk.word_tokenize`), alphanumeric filtering, English stopword and punctuation removal, and Porter stemming (`PorterStemmer`).
- **TF-IDF Vectorization**: Converts preprocessed text into a 3,000-feature TF-IDF representation (`vectorizer.pkl`).
- **Spam Classification**: Uses a trained `MultinomialNB` model (`model.pkl`) with confidence scores (`predict_proba`).
- **Interactive Web UI**: Clean Streamlit app (`app.py`) with automatic NLTK corpus setup and empty-input validation.

## Model & Dataset

- **Dataset**: `spam.csv` (5,572 SMS messages labeled as `ham` or `spam`).
- **Exploration & Training**: Documented in [`sms-spam-detection.ipynb`](sms-spam-detection.ipynb), covering data cleaning, exploratory data analysis (EDA), text preprocessing, and model comparison across multiple classifiers.
- **Selected Model**: `MultinomialNB` with `TfidfVectorizer(max_features=3000)`:
  - **Accuracy**: `97.2%` (`0.97195`)
  - **Precision**: `100.0%` (`1.0`) — zero false positives on the test split (`[[896, 0], [29, 109]]`)

## Project Structure

```text
Email-Spam-Detection/
├── app.py                     # Streamlit web application
├── model.pkl                  # Trained MultinomialNB classifier
├── vectorizer.pkl             # Fitted TfidfVectorizer (max_features=3000)
├── sms-spam-detection.ipynb   # Data cleaning, EDA, and model training notebook
├── spam.csv                   # SMS Spam Collection dataset
├── requirements.txt           # Python dependencies
├── nltk.txt                   # NLTK corpora required for deployment
├── setup.sh                   # Streamlit headless server config script
├── Procfile                   # Process file for PaaS deployment (e.g., Heroku)
├── .gitignore                 # Git ignore rules
└── README.md                  # Project documentation
```

## Getting Started

### Prerequisites

- Python 3.9+

### Installation & Local Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/Harshad2321/Email-Spam-Detection.git
   cd Email-Spam-Detection
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```
   The app will automatically download any missing NLTK data (`punkt`, `punkt_tab`, `stopwords`) on first launch and open in your browser.

## Deployment

The repository includes `Procfile`, `setup.sh`, and `nltk.txt` for deploying to platforms like Heroku or Streamlit Community Cloud:

- `setup.sh` configures Streamlit's headless server and `$PORT`.
- `Procfile` starts the app with `web: sh setup.sh && streamlit run app.py`.
- `nltk.txt` lists the required NLTK corpora (`stopwords`, `punkt`, `punkt_tab`).
