# Does Scouse Humour Help People Cope? Survey Analysis with Python and NLP

MSc Advanced Computer Science, Liverpool Hope University
Module: Data Analytics, February 2024

This project analyses a public survey on Scouse humour, the humour associated with Liverpool, and asks one question:

> **Does Scouse humour influence how people deal with difficult experiences, across different demographic groups?**

The survey mixes multiple-choice questions (Yes / No / Maybe, age group, regional identity) with open-ended text answers. The multiple-choice answers are summarised with descriptive statistics and charts. The free-text answers are analysed with natural language processing: text cleaning, a word cloud, topic modelling and clustering.

## Methods

**1. Text preprocessing** (`preprocessing.py`, using NLTK)
- lower-casing
- collapsing stretched words (`quickkkkk` → `quick`)
- tokenisation and lemmatisation (WordNet)
- removing duplicates and rows with missing values, then saving a cleaned dataset (`preprocessed_dataset.csv`)

**2. Descriptive analysis** (`main.py`, using pandas and Matplotlib)
- answer counts and percentages for the Yes / No / Maybe questions
- age-group and regional-identity distributions (pie charts)
- a grouped bar chart of the "can humour help?" answers for each age group

**3. Topic modelling** (`data.py`, using scikit-learn)
- a word cloud of the open-ended answers to "What makes Scouse humour distinctive?"
- TF-IDF vectorisation, then Latent Dirichlet Allocation (LDA) with 5 topics, listing the top 10 words per topic

**4. Clustering** (`k_mean.py`, using scikit-learn)
- K-means on the TF-IDF vectors of the same answers
- the number of clusters (2–10) is chosen by the **silhouette score**, and the responses in each cluster are printed for inspection

## Main findings

| Question | Yes | No | Maybe |
|---|---|---|---|
| Is there something distinctive about Scouse humour? (n = 351) | 84.0% | 10.3% | 5.7% |
| Can humour help people deal with difficult experiences? (n = 351) | 92.9% | 0.9% | 6.3% |

- Most respondents were aged 25–34 or 35–44.
- The LDA topics and K-means clusters point to the same themes: **quick wit, sarcasm and self-deprecation, dry humour, the accent, local slang and dialect**. For example, one cluster grouped nearly every answer that described the humour as "witty".
- The 25–34 age group gave the most "No" answers to the coping question, but it is also the largest group (about 30% of respondents), so this should not be over-interpreted.

**Caveats** (discussed in the report): keyword-based clustering simplifies attitudes that are actually complex, and LDA and K-means results change with parameter choices, so the topics should be read as exploratory rather than conclusive.

## Repository contents

| File | Description |
|---|---|
| `7348_Sahar_Mirzabaki_ResearchProject23011185_...pdf` | Full research report (9 pages) with charts, topics and clusters |
| `source code Sahar Mirzabaki.zip` | Source code and data (contents below) |

Contents of the zip (`sourceCode/`):

| File | Description |
|---|---|
| `main.py` | Descriptive statistics and charts |
| `preprocessing.py` | NLTK text-cleaning function shared by the other scripts |
| `data.py` | Cleaning, word cloud and LDA topic modelling |
| `k_mean.py` | TF-IDF + K-means clustering with silhouette-based choice of *k* |
| `ScouseHumour.csv` | Raw survey data |
| `preprocessed_dataset.csv` | Cleaned survey data (produced by `data.py`) |

## Running it

```bash
unzip "source code Sahar Mirzabaki.zip"
cd sourceCode
pip install pandas matplotlib scikit-learn nltk wordcloud
python main.py       # descriptive statistics and charts
python data.py       # preprocessing, word cloud, LDA topics
python k_mean.py     # K-means clustering
```

NLTK downloads the `punkt`, `stopwords` and `wordnet` resources on the first run.

## Tools

Python · pandas · NLTK · scikit-learn (TF-IDF, LDA, K-means, silhouette score) · Matplotlib · WordCloud

## Author

Sahar Mirzabaki · [LinkedIn](https://www.linkedin.com/in/sahar-mirzabaki) · [GitHub](https://github.com/SaharMb90)
