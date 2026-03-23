# Financial Sentiment Analyzer

A comprehensive machine learning project for analyzing sentiment in financial text data. Built with **TF-IDF baselines**, **Pre-trained FinBERT transformers**, and an interactive **Streamlit dashboard**.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.55+-red.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7+-orange.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10+-yellow.svg)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)

---

## Table of Contents

- [Features](#features)
- [Model Performance](#model-performance)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [Train Models](#train-models)
  - [Evaluate Models](#evaluate-models)
  - [Make Predictions](#make-predictions)
  - [Run Streamlit App](#run-streamlit-app)
- [Dashboard Features](#dashboard-features)
- [Dataset](#dataset)
- [API Usage](#api-usage)
- [Explainability](#explainability)
- [Deployment](#deployment)
- [Interview Preparation](#interview-preparation)
- [References](#references)
- [License](#license)

---

## Features

### Core Capabilities
- **8 Machine Learning Models**: From traditional ML to state-of-the-art transformers
- **Interactive Dashboard**: Beautiful Streamlit app with real-time analysis
- **Explainability**: Word importance visualization for model interpretability
- **Batch Processing**: Upload CSV/TXT files for bulk sentiment analysis
- **Model Comparison**: Comprehensive evaluation metrics and side-by-side comparison

### Advanced Features
- **AI-Powered Insights**: Natural language explanations of predictions
- **Word Insights**: Discover most influential positive/negative/neutral words
- **Sentiment Trend Analysis**: Bullish/Bearish/Mixed trend detection for batch data
- **Market Outlook Reports**: Automated summary generation for bulk analysis
- **Pre-trained FinBERT**: No training required - instant financial sentiment analysis

---

## Model Performance

| Model | Type | Accuracy | F1 (macro) | F1 (weighted) | Best For |
|-------|------|----------|------------|---------------|----------|
| **Gradient Boosting** | TF-IDF + Ensemble | **94.0%** | **0.92** | **0.94** | Highest accuracy |
| **SVM** | TF-IDF + Linear | 92.0% | 0.90 | 0.92 | Balanced performance |
| **FinBERT (Pre-trained)** | Transformer | ~90%* | ~0.88* | ~0.90* | Context understanding |
| Voting Ensemble | TF-IDF + Multi-model | 88.5% | 0.85 | 0.89 | Robust predictions |
| Logistic Regression | TF-IDF + Linear | 88.5% | 0.84 | 0.89 | Fast & interpretable |
| Random Forest | TF-IDF + Tree | 87.6% | 0.84 | 0.88 | Feature importance |
| MLP Neural Network | TF-IDF + Deep | 87.6% | 0.84 | 0.88 | Non-linear patterns |
| Naive Bayes | TF-IDF + Probabilistic | 86.3% | 0.81 | 0.86 | Baseline reference |

*\*FinBERT performance on Financial PhraseBank dataset (pre-trained, no fine-tuning)*

---

## Project Structure

```
mlProjectFinancialSent/
├── app/
│   └── app.py                  # Streamlit dashboard (main entry)
├── src/
│   ├── preprocess.py           # Data loading & text cleaning
│   ├── train.py                # Model training (all 7 baseline models)
│   ├── model.py                # Transformer models (FinBERT fine-tuning)
│   ├── evaluate.py             # Model evaluation & comparison
│   ├── predict.py              # Inference & prediction API
│   ├── explain.py              # Word importance & explainability
│   ├── finbert_pretrained.py   # Pre-trained FinBERT wrapper
│   └── llm_explain.py          # Natural language explanation generation
├── data/
│   ├── raw/                    # Financial PhraseBank dataset
│   └── processed/              # Train/val/test splits
├── models/                     # Saved trained models (.joblib)
├── notebooks/
│   └── eda.ipynb              # Exploratory data analysis
├── .streamlit/
│   └── config.toml            # Streamlit configuration
├── requirements.txt           # Full dependencies
├── requirements-deploy.txt    # Deployment dependencies (lighter)
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/hemangbhat/FinSentAnalyzer.git
cd FinSentAnalyzer
```

### 2. Create virtual environment

```bash
python -m venv venvMlProject

# Windows
venvMlProject\Scripts\activate

# Linux/Mac
source venvMlProject/bin/activate
```

### 3. Install dependencies

```bash
# Full installation (includes PyTorch for FinBERT)
pip install -r requirements.txt

# Lightweight installation (for deployment without transformers)
pip install -r requirements-deploy.txt
```

### 4. Download dataset

The Financial PhraseBank dataset should be in `data/raw/FinancialPhraseBank-v1.0/`.

Alternatively, it will be automatically downloaded from HuggingFace datasets.

---

## Usage

### Train Models

```bash
# Train ALL baseline models (recommended)
python src/train.py --model baselines

# Train specific baseline model
python src/train.py --model svm
python src/train.py --model logreg
python src/train.py --model naive_bayes
python src/train.py --model random_forest
python src/train.py --model gradient_boosting
python src/train.py --model mlp

# Train voting ensemble
python src/train.py --model ensemble

# Fine-tune FinBERT (requires GPU for reasonable speed)
python src/train.py --model finbert --epochs 3
```

### Evaluate Models

```bash
# Compare all trained models
python src/evaluate.py

# Evaluate specific model on test set
python src/evaluate.py --model baseline_svm --split test

# Save results and plot confusion matrices
python src/evaluate.py --save --plot
```

### Make Predictions

```bash
# Single prediction
python src/predict.py --text "Company reports strong quarterly earnings"

# Batch prediction from file
python src/predict.py --file input.csv --output results.csv

# Interactive mode
python src/predict.py

# List all available models
python src/predict.py --list-models
```

### Run Streamlit App

```bash
streamlit run app/app.py
```

The app will open at `http://localhost:8501`

---

## Dashboard Features

### 1. Single Analysis
- Enter any financial text
- Get instant sentiment prediction
- View confidence scores and probability distribution
- AI-generated natural language explanation

### 2. Batch Processing
- Upload CSV or TXT files
- Analyze hundreds of texts at once
- Download results with predictions
- Sentiment distribution visualization
- **Market Outlook Report**: Bullish/Bearish/Mixed trend analysis

### 3. Explainability
- Interactive word importance visualization
- See which words drive predictions
- Understand model decision-making

### 4. Word Insights
- Discover top positive/negative/neutral words
- Learn the vocabulary that influences predictions
- Feature importance summary

### 5. Model Info
- View current model details
- Compare all 8 models
- See accuracy, F1 scores, and features
- Model selection guidance

---

## Dataset

**Financial PhraseBank** by Malo et al. (2014)

- **4,840 sentences** from financial news articles
- Annotated by **16 financial experts**
- **3 sentiment classes**: Positive, Neutral, Negative
- Using **100% annotator agreement subset** (2,264 high-quality sentences)

### Class Distribution
| Sentiment | Count | Percentage |
|-----------|-------|------------|
| Neutral | ~1,570 | 59% |
| Positive | ~620 | 23% |
| Negative | ~470 | 18% |

---

## API Usage

```python
from src.predict import SentimentPredictor

# Initialize predictor with any model
predictor = SentimentPredictor("baseline_svm")  # or "finbert_pretrained"

# Single prediction
result = predictor.predict("Company beats earnings expectations")
print(result)
# {
#     'text': 'Company beats earnings expectations',
#     'prediction': 2,
#     'label': 'positive',
#     'confidence': 0.87,
#     'probabilities': {'negative': 0.05, 'neutral': 0.08, 'positive': 0.87}
# }

# Batch prediction
results = predictor.predict([
    "Revenue increased by 25%",
    "Stock prices fell sharply",
    "Dividend policy unchanged"
])
for r in results:
    print(f"{r['label']}: {r['text']}")
```

### Using Pre-trained FinBERT

```python
from src.finbert_pretrained import predict_with_finbert

# No training needed - instant predictions
result = predict_with_finbert("Markets rally on positive economic data")
print(f"Sentiment: {result['label']} ({result['confidence']:.1%})")
# Sentiment: positive (89.2%)
```

---

## Explainability

### Word Importance Visualization

```python
from src.explain import explain_prediction_baseline

explanation = explain_prediction_baseline(
    "Company reports strong earnings growth",
    model_name="baseline_svm"
)

# Top positive indicators
print(explanation["positive_words"])
# [('growth', 0.15), ('strong', 0.12), ('earnings', 0.08)]

# Top negative indicators
print(explanation["negative_words"])
# [('loss', -0.02), ('decline', -0.01)]
```

### Natural Language Explanations

```python
from src.llm_explain import generate_explanation_template

text = "The company reported record profits this quarter"
explanation = generate_explanation_template(text, "positive", 0.92)
print(explanation)
# "This text expresses POSITIVE sentiment (92% confidence).
#  Key indicators: 'record profits' suggests strong performance..."
```

---

## Deployment

### Streamlit Cloud (Recommended)

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Set main file path: `app/app.py`
5. Deploy!

### HuggingFace Spaces

1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces)
2. Select "Streamlit" as the SDK
3. Upload your files or connect to GitHub
4. The app will auto-deploy

### Local Docker

```bash
docker build -t financial-sentiment .
docker run -p 8501:8501 financial-sentiment
```

