"""Shared code for the Spotify hit-prediction project.

Everything the notebooks must agree on lives here: paths, data loading,
the feature groups, the custom preprocessing steps, the preprocessing
pipeline itself, and the plot style.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

KAGGLE_DATASET = "joebeachcapital/30000-spotify-songs"
RAW_FILE = "spotify_songs.csv"

# Repo root = parent of src/
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20


def ensure_dirs() -> None:
    """Create the output folders (they are git-ignored, so may not exist)."""
    for d in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_raw(force_download: bool = False) -> pd.DataFrame:
    """Return the raw Spotify songs table, downloading it from Kaggle if needed.

    The dataset is public, so kagglehub needs no credentials. If Kaggle ever
    asks for them, set KAGGLE_USERNAME / KAGGLE_KEY as environment variables
    (locally) or as Colab Secrets -- never in notebook code.
    """
    ensure_dirs()
    csv_path = RAW_DIR / RAW_FILE
    if force_download or not csv_path.exists():
        import kagglehub

        kagglehub.dataset_download(
            KAGGLE_DATASET,
            path=RAW_FILE,
            output_dir=str(RAW_DIR),
            force_download=force_download,
        )
    return pd.read_csv(csv_path)


# ---------------------------------------------------------------------------
# Feature groups (defined once so notebooks 2 and 3 agree)
# ---------------------------------------------------------------------------
TARGET = "is_hit"
# Numeric features: capped at the 1st / 99th percentile, then (optionally) scaled
NUMERIC = ["danceability", "energy", "loudness", "valence", "tempo", "duration_min",
           "dance_energy", "valence_energy", "name_len", "name_words", "song_age_years"]
# Right-skewed features (most songs near 0): log(1+x) first, then capped
SKEWED = ["speechiness", "acousticness", "instrumentalness", "liveness"]
# Already 0/1
BINARY = ["mode", "is_remix", "has_feat", "is_remaster", "is_live", "is_instrumental",
          "date_is_year_only", "is_friday_release"]
# Few categories with no order -> one-hot. release_month is a label too: 0 = month unknown, and
# December (12) is next to January (1), so it must not be treated as a quantity.
ONEHOT = ["genre", "key", "release_month"]
TARGET_ENCODED = ["subgenre", "track_artist"]  # many categories -> target encoding
FREQUENCY_ENCODED = ["track_artist"]       # artist catalogue size
# "Exposure" features: counts of how often a song (or its album) shows up in the playlists.
# They are partly a consequence of popularity and are counted over the whole table before the
# train/test split, so they are used only in a comparison model, never in the main one.
EXPOSURE = ["n_playlists", "n_genres", "n_versions", "album_n_tracks"]

MODEL_COLUMNS = NUMERIC + SKEWED + BINARY + ONEHOT + ["subgenre", "track_artist"] + EXPOSURE


# ---------------------------------------------------------------------------
# Custom pipeline steps. Each one learns its parameters in fit() -- i.e. from
# the training data (or training folds) only -- and re-applies them in transform().
# ---------------------------------------------------------------------------
class Winsorizer(BaseEstimator, TransformerMixin):
    """Cap each numeric column at its [lower, upper] quantiles (outlier handling)."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.quantile(X, self.lower, axis=0)
        self.upper_ = np.quantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Replace categories seen fewer than `min_count` times (and unseen ones) with 'Other'."""

    def __init__(self, min_count=5):
        self.min_count = min_count

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.frequent_ = []
        for col in X.columns:
            counts = X[col].value_counts()
            self.frequent_.append(set(counts[counts >= self.min_count].index))
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for col, keep in zip(X.columns, self.frequent_):
            X[col] = X[col].where(X[col].isin(keep), "Other")
        return X.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode a category by how many times it appears in the training data (unseen -> 0)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.counts_ = [X[col].value_counts() for col in X.columns]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = [X[col].map(c).fillna(0).to_numpy(dtype=float) for col, c in zip(X.columns, self.counts_)]
        return np.column_stack(out)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_count" for c in input_features], dtype=object)


class NamedTargetEncoder(TargetEncoder):
    """scikit-learn's TargetEncoder, with '_te' appended to the output column names."""

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_te" for c in super().get_feature_names_out(input_features)], dtype=object)


def make_preprocessor(scale: bool = False, exposure: bool = False, exclude=()):
    """Build the preprocessing step used in front of every model.

    scale    -- standardise numeric columns (needed for linear models, not for trees)
    exposure -- also include the playlist-exposure features (comparison model only)
    exclude  -- input columns to leave out (result of feature selection)
    """
    scaler = [StandardScaler()] if scale else []
    log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")

    # The data has no missing numeric values; the median imputer only makes the pipeline safe
    # for new songs that might have one (the median is learned from the training data).
    def impute():
        return SimpleImputer(strategy="median")

    steps = [
        ("num", make_pipeline(impute(), Winsorizer(), *scaler), NUMERIC),
        ("skew", make_pipeline(impute(), log1p, Winsorizer(), *scaler), SKEWED),
        ("bin", "passthrough", BINARY),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ONEHOT),
        ("target", make_pipeline(RareCategoryGrouper(min_count=5),
                                 NamedTargetEncoder(target_type="binary", random_state=RANDOM_STATE),
                                 *scaler), TARGET_ENCODED),
        ("freq", make_pipeline(FrequencyEncoder(), log1p, *scaler), FREQUENCY_ENCODED),
    ]
    if exposure:
        steps.append(("exposure", make_pipeline(impute(), Winsorizer(), *scaler), EXPOSURE))
    # Feature selection: drop the excluded input columns, and any group left empty
    steps = [(name, trans, [c for c in cols if c not in exclude]) for name, trans, cols in steps]
    steps = [s for s in steps if s[2]]
    return ColumnTransformer(steps, verbose_feature_names_out=False)


# ---------------------------------------------------------------------------
# Plot style: one consistent, colour-blind-safe look for every figure
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Class colours follow the class everywhere: not-hit = blue, hit = orange
CLASS_COLORS = {0: BLUE, 1: ORANGE}
CLASS_LABELS = {0: "Not hit", 1: "Hit"}


def set_plot_style() -> None:
    """Apply the project's matplotlib style (call once per notebook)."""
    import matplotlib as mpl
    from cycler import cycler

    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "figure.dpi": 100, "savefig.dpi": 150,
        "font.family": "sans-serif", "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "axes.prop_cycle": cycler(color=[BLUE, ORANGE, AQUA, "#f2a600",
                                         "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]),
    })


def sequential_cmap():
    """Single-hue (blue) light-to-dark colormap for magnitudes."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def diverging_cmap():
    """Blue <-> red colormap with a neutral grey midpoint, for correlations."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "div_blue_red", ["#0f4a96", "#338ced", "#efefef", "#ec4647", "#a32021"])


def ensure_processed(filename: str, upstream_notebook: str) -> Path:
    """Return the path of a processed file, running the notebook that creates it if missing.

    Lets each notebook be opened on its own (e.g. from a fresh Colab runtime)
    without the reader having to run the earlier ones by hand.
    """
    path = PROCESSED_DIR / filename
    if not path.exists():
        import subprocess
        import sys

        nb = ROOT / "notebooks" / upstream_notebook
        print(f"{filename} not found - running {upstream_notebook} first ...")
        run = subprocess.run(
            [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
             "--execute", "--output-dir", str(DATA_DIR / "_runs"), str(nb)],
            capture_output=True, text=True,
        )
        if run.returncode != 0:
            # Show the end of the error so the cause is visible in the calling notebook
            print(run.stderr[-4000:])
            raise RuntimeError(f"{upstream_notebook} failed - see the error printed above.")
    return path


def save_fig(fig, name: str) -> Path:
    """Save a matplotlib figure to reports/figures and return its path."""
    ensure_dirs()
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path
