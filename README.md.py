# Customer Sentiment Analysis 🧠📊

**Tools:** Python, Pandas, TextBlob, Matplotlib, Seaborn, Power BI

## Overview
This project performs end-to-end sentiment analysis on customer reviews to identify product satisfaction and insights.
It processes text data, classifies sentiments, and exports ready-to-visualize CSVs for business reporting.

## Features
- Cleaned and preprocessed text data.
- Calculated polarity and subjectivity using NLP (TextBlob).
- Classified sentiments as Positive, Neutral, or Negative.
- Aggregated results by product for KPI tracking.
- Created visualization-ready CSVs and sentiment charts.

## Outputs
| Type | File |
|------|------|
| Processed Data | `data/reviews_processed.csv` |
| BI Summary | `outputs/sentiment_summary.csv` |
| Sentiment Plot | `outputs/sentiment_distribution.png` |
| Keyword Insights | `outputs/pos_top_words.csv`, `outputs/neg_top_words.csv` |

## Run Instructions
```bash
pip install -r requirements.txt
python -m textblob.download_corpora
python main.py
