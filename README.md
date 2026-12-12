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

**Result:** a tuned XGBoost model reaches **PR-AUC 0.645** and **ROC-AUC 0.839** on a held-out test set of 5,232 songs
(a random guess scores 0.234 and 0.5). Among the 5% of songs the model scores highest, 87% are real hits, against 23% overall.

| Test-set metric | Value |
|---|---|
| PR-AUC | 0.645 |
| ROC-AUC | 0.839 |
| Precision | 0.526 |
| Recall | 0.676 |
| F1 | 0.592 |

The artist's track record, the subgenre and the age of the song are the strongest predictors; audio features help but carry less signal.
For artists the model has never seen, cross-validated PR-AUC drops from 0.617 to 0.473.

## Repository contents

| Path | What it is |
|---|---|
| `notebooks/01_data_prep_and_eda.ipynb` | Data preparation and exploratory data analysis |
| `notebooks/02_cleansing_and_features.ipynb` | Data cleansing, categorical encoding, feature engineering, train/test split |
| `notebooks/03_modeling_and_evaluation.ipynb` | Feature selection, scaling, model selection, tuning, evaluation |
| `src/spotify_utils.py` | Shared code: data loading, preprocessing pipeline steps, plot style |
| `docs/Project_Overview.docx` | Project overview document |
| `docs/Presentation.pptx` | Presentation |
| `docs/ELI5.md` | Plain-language explanation of the project, step by step |
| `reports/figures/` | Figures produced by the notebooks |
| `requirements.txt` | Python packages |

## How to run

Run the notebooks **in order** (1, 2, 3) with *Run All*. Each notebook saves its output to `data/processed/` for the next one.
If you open notebook 2 or 3 first, it runs the earlier notebooks automatically.

**Locally** (Python 3.12):

```bash
pip install -r requirements.txt
jupyter lab
```

**Google Colab:** open a notebook from GitHub in Colab and choose *Runtime > Run all*. The first cell clones this repository and installs the requirements.
Before that works, set `REPO_URL` in the first code cell of each notebook to this repository's URL.

Notebook 3 trains and tunes three models; expect it to take several minutes.
