# Fake News Detection Using NLP-Based Machine Learning Models

PBL 35 project. Classifies news articles as real or fake using TF-IDF and Bag-of-Words features, and compares Multinomial Naive Bayes, Logistic Regression and Random Forest using accuracy, precision, recall and F1-score.

## Project structure

```
fake_news_pbl35/
├── data/                       # place Fake.csv and True.csv here (see data/README.md)
├── results/                    # generated tables and confusion matrix plots
├── scripts/make_sample_data.py # creates small synthetic data for a quick test
├── src/preprocess.py           # text cleaning, stopword removal, stemming
├── main.py                     # full pipeline: features, training, evaluation
├── requirements.txt
└── README.md
```

## Setup

Requires Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

1. Download the Kaggle Fake News dataset and copy `Fake.csv` and `True.csv` into `data/`.
2. Run the full pipeline:

```bash
python main.py
```

For a quicker run on a subset of the data:

```bash
python main.py --sample-size 5000
```

Outputs are written to `results/`:

- `model_comparison.csv`: accuracy, precision, recall and F1 for each model and feature type
- `confusion_*.png`: confusion matrix for each model

## Quick test without the Kaggle data

```bash
python scripts/make_sample_data.py --out-dir data --n 300
python main.py --sample-size 500
```

The synthetic data is only for checking that the code runs. Its scores are not meaningful.

## Method summary

1. Combine title and body text, and label fake articles 1 and real articles 0.
2. Remove duplicates, lowercase, strip URLs, HTML, punctuation and digits, remove English stopwords, and stem.
3. Build Bag-of-Words and TF-IDF features (unigrams and bigrams, up to 50,000 features).
4. Split 80:20 with stratification (random seed 42).
5. Train Naive Bayes, Logistic Regression and Random Forest, and evaluate on the held-out test set.

## Pushing to GitHub

```bash
git init
git add .
git commit -m "Fake news detection PBL 35"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

## Results

Results are reported in the project report. Fill in the final numbers from `results/model_comparison.csv`.
