# Spotify Hit Prediction

## How to get the data

**You do not need to download anything by hand.** The first notebook downloads the dataset from Kaggle automatically
(with `kagglehub`) and stores it in `data/raw/`. The dataset is public, so no Kaggle account or API key is required.

- Dataset: [30,000 Spotify Songs](https://www.kaggle.com/datasets/joebeachcapital/30000-spotify-songs) (`spotify_songs.csv`, 32,833 rows, 23 columns)
- Manual alternative: download `spotify_songs.csv` from the link above and place it in `data/raw/`.
- If Kaggle ever asks for credentials, set `KAGGLE_USERNAME` and `KAGGLE_KEY` as environment variables, or as **Colab Secrets** when running in Colab.
  Never write them in a notebook.

## The project

**Objective:** predict whether a song is a **hit** (Spotify popularity of 60 or more, about the top quarter of songs)
from its audio profile, genre, artist and release context, so that a label or artist can rank tracks by hit potential.

**Result:** a tuned XGBoost model reaches **PR-AUC 0.640** (95% interval 0.612 to 0.666) and **ROC-AUC 0.836** on a held-out test set of 4,957 songs
(a random guess scores 0.238 and 0.5). Among the 5% of songs the model scores highest, 85% are real hits, against 24% overall.

| Test-set metric | Value |
|---|---|
| PR-AUC | 0.640 |
| ROC-AUC | 0.836 |
| Precision | 0.525 |
| Recall | 0.684 |
| F1 | 0.594 |

The artist's track record, the subgenre and the age of the song are the strongest predictors; audio features help but carry less signal.
For artists the model has never seen, cross-validated PR-AUC drops from 0.611 to 0.469.

The raw table has one row per song per playlist. It is reduced to one row per song (24,788 songs), matching versions of a song by base title and artist,
so that a remaster or a "feat." variant of a training song cannot turn up in the test set.

## The other course methods (notebook 4)

Notebooks 1 to 3 follow the project brief. Notebook 4 runs every other method taught in the course on the same training data,
under the same cross-validation, without touching the test set. None of them improves on the final model.

| Topic | Result |
|---|---|
| Hypothesis tests (Mann-Whitney U, chi-square) | Audio differences between hits and other songs are real but small; genre matters more |
| Isolation Forest | Flags quiet instrumental tracks; removing them changes nothing |
| KNN and iterative imputation | Simulation only (the data has no gaps): both beat mean imputation |
| Decision tree, extra trees, KNN, Naive Bayes, SVM | PR-AUC 0.50 to 0.60, below XGBoost (0.611) |
| Grid search, out-of-bag score | Small gains for the tree and KNN; OOB is more optimistic than cross-validation |
| Class weights, over/under-sampling, SMOTE | Ranking unchanged; same effect as the tuned threshold |
| PCA and K-means | No strong structure in the audio features; components lose signal |
| Text mining (TF-IDF on titles) | Weak signal alone; no gain over the hand-made title flags |
| Linear, ridge and lasso regression | R² 0.157 on the popularity score; classification suits the question better |
| Time series | Trend and season are visible, but the series cannot be forecast |

## Repository contents

| Path | What it is |
|---|---|
| `notebooks/01_data_prep_and_eda.ipynb` | Data preparation and exploratory data analysis [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TzachX/spotify-hit-prediction/blob/master/notebooks/01_data_prep_and_eda.ipynb) |
| `notebooks/02_cleansing_and_features.ipynb` | Data cleansing, categorical encoding, feature engineering, train/test split [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TzachX/spotify-hit-prediction/blob/master/notebooks/02_cleansing_and_features.ipynb) |
| `notebooks/03_modeling_and_evaluation.ipynb` | Feature selection, scaling, model selection, tuning, evaluation [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TzachX/spotify-hit-prediction/blob/master/notebooks/03_modeling_and_evaluation.ipynb) |
| `notebooks/04_more_course_methods.ipynb` | The other methods from the course, tried on the same data (see above) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TzachX/spotify-hit-prediction/blob/master/notebooks/04_more_course_methods.ipynb) |
| `src/spotify_utils.py` | Shared code: data loading, preprocessing pipeline steps, plot style |
| `docs/Project_Overview.docx` | Project overview document |
| `docs/Presentation.pptx` | Presentation |
| `docs/ELI5.md` | Plain-language explanation of the project, step by step |
| `docs/notebook_guide/index.html` | Walkthrough of the four notebooks: each step with its code, result and a glossary (open in a browser) |
| `reports/figures/` | Figures produced by the notebooks |
| `requirements.txt` | Python packages |

## How to run

Run the notebooks **in order** (1, 2, 3, 4) with *Run All*. Each notebook saves its output to `data/processed/` for the next one.
If you open a later notebook first, it runs the earlier notebooks automatically.

**Locally** (Python 3.12):

```bash
pip install -r requirements.txt
jupyter lab
```

**Google Colab:** click an *Open in Colab* badge in the table above and choose *Runtime > Run all*. The first cell clones this repository and installs the requirements.

Notebook 3 trains and tunes three models and took about 3 minutes on a 24-core desktop; notebook 4 took about 1 minute. Expect longer on a laptop or in Colab.
