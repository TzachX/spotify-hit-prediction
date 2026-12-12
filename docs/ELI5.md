# The project, explained simply

A plain-language guide to what we built and why, for presenting in class. Each section follows one step of the project brief.
Words in **bold** are the technical terms you may be asked about; the sentence around them is the simple version.

## The one-minute version

We taught a computer to guess whether a song is a **hit**.

We gave it about 26,000 Spotify songs. For each song it could see things like who the artist is, what kind of music it is, when it came out, and how the song sounds (loud, danceable, instrumental and so on). It could not see how popular the song is, because that is the answer it has to guess.

After practising on 21,000 songs, it was tested on 5,200 songs it had never seen. If you ask it for the 5% of songs it is most sure about, **87 out of 100 are real hits**. Picking songs at random, only 23 out of 100 would be.

**Why it matters:** a record label gets far more songs than it can promote. A tool that ranks songs by their chance of becoming a hit tells them where to look first.

## The data

- **Where it is from:** a public Kaggle dataset, "30,000 Spotify Songs".
- **Size:** 32,833 rows and 23 columns.
- **What is in it:** song name, artist, album, release date, the playlist the song was found in (with its genre and subgenre), a popularity score from 0 to 100, and 12 numbers Spotify computes from the audio (danceability, energy, loudness, tempo and others).
- **What a "hit" means here:** a popularity score of 60 or more. About 1 song in 4 qualifies (23%).

## Step 1: Data preparation ("tidy the table")

*Notebook 1.*

**The problem.** Each row in the file was a song *inside a playlist*. A song that sits in 8 playlists appeared 8 times. Some songs also appeared several times under different IDs (single, album version, re-release).

**Think of it like this:** a class list where popular kids are written down once for every club they belong to. Before counting anything, you need each kid once.

**What we did**
- Squashed the table to **one row per song**: 32,833 rows became 26,163 songs. We kept the most popular version of each song.
- So that the playlist information was not lost, we kept it as new columns: how many playlists the song is in, and its main genre and subgenre.
- **Reduced large categories:** there are about 10,700 different artists, and most have one or two songs. Artists with fewer than 5 songs were put in one group called "Other".
- **Removed redundant columns:** ID codes and playlist / album names that carry no useful information.
- Created the answer column `is_hit` (1 if popularity is 60 or more, else 0).

**Why the squashing matters:** without it, the same song could be in the practice set and in the exam. The computer would look clever by remembering, not by learning.

## Step 2: Exploratory data analysis ("look before you build")

*Notebook 1.*

Before building a model we looked at the data with tables and charts.

**What we did**
- An **instant report** (an automatic summary of every column).
- Charts comparing hits with non-hits.
- A **correlation** check: which columns move together.

**What we found**
- **How a song sounds says only a little.** Hits and non-hits sound similar on average. The clearest difference: hits are almost never instrumental.
- **The kind of music says a lot.** 33% of pop songs are hits but only 9% of EDM songs. By subgenre it ranges from 4% to 45%.
- **The artist says a lot.** Songs by artists with one song in the data are hits 11% of the time; for artists with five or more songs it is 30% or higher.
- **A trap.** Songs in many playlists are almost always hits (93% of songs in five or more playlists). But songs get added to playlists *because* they are popular. Using that to predict popularity is like predicting who won the race by checking who is holding the trophy. We set those columns aside (more in Step 6).

## Step 3: Data cleansing ("fix or remove the broken bits")

*Notebook 2.*

- **Missing values:** 4 songs had no name and no artist. You cannot guess a name, so we removed them.
- **Impossible values:** 2 songs had values that cannot be real (a tempo of zero, a "song" a few seconds long). Removed.
- **Messy dates:** the release date came in three formats (full date, year and month, year only). We converted them all to real dates.
- **Outliers** (extreme values): a few songs are very long or very quiet. We did not delete them. We **capped** them: anything beyond the top or bottom 1% is pulled back to that limit. Like saying "anything over 8 minutes counts as 8 minutes", so one strange song cannot distort the model.
- Columns where most values are near zero with a long tail (for example speechiness) got a **log transform**, which squeezes the tail.

## Step 4: Categorical encoding ("turn words into numbers")

*Notebook 2.*

A model only understands numbers, so words like "pop" must be converted. We chose a method per column:

| Column | Method | Simple explanation |
|---|---|---|
| Genre (6 values) | **One-hot encoding** | One yes/no column per genre: "is it pop?", "is it rock?" |
| Musical key (12 values) | **One-hot encoding** | Same idea. The key is a label, not an amount. |
| Subgenre (24 values) | **Target encoding** | Replace the subgenre with its hit rate, for example "dance pop" becomes 0.42. |
| Artist (thousands) | **Target encoding** + **frequency encoding** | Two numbers: how often this artist's songs are hits, and how many songs the artist has. |

We did not use **label encoding** (pop = 1, rock = 2, rap = 3) because it invents an order: the model would think rap is "three times pop".

**The catch with target encoding:** it uses the answer column, so it can cheat. If an artist has one song and it is a hit, "this artist's hit rate = 100%" gives the answer away. To prevent this, each song's value is computed from *other* songs only, and the values are learned from the practice data only.

## Step 5: Feature engineering ("make new clues from old ones")

*Notebook 2.*

We created new columns that describe the song more usefully:

- **From the date:** how old the song is, its release month, and whether it came out on a Friday (the music industry's official release day).
- **From the title:** is it a remix, does it feature another artist, is it a remaster or a live version, and how long the title is.
- **From the audio numbers:** combinations such as danceability times energy ("is it a banger?").
- **From the artist:** how many songs the artist has, and their past hit rate.

Some of these worked well: songs with a featured artist are hits 38% of the time (22% otherwise), and remixes only 12% (25% otherwise).

## The train / test split ("practice questions and a sealed exam")

*Notebook 2.*

We split the songs: **80% for training** (20,925 songs) and **20% for testing** (5,232 songs).

The test set is a sealed exam. The model never sees it while learning, and we do not look at it while making decisions. We open it once, at the very end. If we peeked and adjusted, the final score would be too optimistic.

## Step 6: Feature selection ("keep only the useful clues")

*Notebook 3.*

More columns is not always better. We measured each feature's usefulness in three ways:

1. A **penalty model** (L1 / Lasso): a model that pays a price for every feature it uses, so it drops the useless ones.
2. **Permutation importance:** shuffle one column so it becomes nonsense and see how much worse the model gets. No change means the column was not helping.
3. **SHAP:** measures how much each feature pushes each individual prediction up or down.

**Result:** all three agreed on the top three: the artist, the subgenre and the song's age. Four features did nothing and were removed. 25 features remain.

**The trap from Step 2:** adding the "number of playlists" columns would raise the score from 0.61 to 0.69. We left them out on purpose, because a label deciding whether to promote a new song does not know yet how many playlists it will be in.

## Step 7: Scaling ("put everything on the same ruler")

*Notebook 3.*

Tempo runs from about 50 to 200. Danceability runs from 0 to 1. Some models think big numbers are more important. **Standardization** rescales every column to the same range (average 0, spread 1).

We used it for logistic regression, which needs it. Tree-based models only ask questions like "is tempo above 120?", so the scale makes no difference to them.

## Step 8: Modeling setup ("how we check our work")

*Notebook 3.*

We used **5-fold cross-validation**: cut the training data into 5 parts, train on 4, check on the 5th, and repeat so that each part is the checker once. Averaging 5 scores is more trustworthy than a single check.

**How we score.** Only 23% of songs are hits, so **accuracy** is misleading: a model that always says "not a hit" is right 77% of the time and useless. We used:
- **Precision:** of the songs the model called hits, how many really are?
- **Recall:** of the real hits, how many did the model find?
- **F1:** a single number balancing the two.
- **PR-AUC** (our main score): summarises precision and recall together. A random guesser gets 0.23; perfect is 1.0.
- **ROC-AUC:** the chance the model ranks a random hit above a random non-hit. Random is 0.5; perfect is 1.0.

## Step 9: Model selection and tuning ("pick the best student, then coach them")

*Notebook 3.*

We tried four models:

| Model | Simple explanation | PR-AUC (cross-validation) |
|---|---|---|
| Baseline | Ignores the song and always guesses the average | 0.234 |
| Logistic regression | Adds up weighted clues: a simple formula | 0.557 |
| Random forest | Hundreds of decision trees that vote | 0.602 |
| **XGBoost** | Trees built one after another, each fixing the previous one's mistakes | **0.617** |

**Fine tuning:** each model has settings (how many trees, how deep, how fast to learn). We tried random combinations (**random search**) and kept the best, judged by cross-validation only. Tuning helped just a little (0.610 to 0.617 for XGBoost), which tells us the limit is the information in the data, not the settings.

**Decision threshold:** the model gives a probability, for example "31% chance of a hit". We chose to call it a hit when the probability is above 0.24, the value that best balances precision and recall.

**An honesty check:** how does it do on artists it has never seen? Worse: PR-AUC falls from 0.617 to 0.473. That is still twice as good as guessing, but it shows the model leans on the artist's history.

## Step 10: Evaluation ("open the sealed exam")

*Notebook 3.*

With everything decided, we ran the model once on the 5,232 test songs.

| Score | Test result | Meaning |
|---|---|---|
| PR-AUC | 0.645 | Random guessing gives 0.234 |
| ROC-AUC | 0.839 | Ranks a hit above a non-hit 84% of the time |
| Precision | 0.526 | About half the songs it calls hits are hits (random: 23%) |
| Recall | 0.676 | It finds about two thirds of all hits |
| F1 | 0.592 | Balance of the two |

- The test scores are about the same as the cross-validation scores, so the model did not just memorise the practice data (no **overfitting**).
- **As a ranking tool:** in its top 5% of songs, 87% are hits. In its top 10%, 76%.
- **What it learned:** who the artist is matters most, then the subgenre, then the song's age. For the sound itself: hits are rarely instrumental, tend to be loud and danceable, and remixes do worse.

## Step 11: Deployment

Not required for this project, so we did not do it.

## Step 12: Documentation

- Three notebooks with explanations in every section; each runs from top to bottom with "Run All".
- A project overview document, a presentation and this guide.
- A README that explains how to get the data, and a `requirements.txt` listing the libraries.

## What to say about the limits

- **It predicts popularity, not quality,** and popularity was measured at one moment (early 2020).
- **Fame matters more than sound.** The model is much better for known artists than for new ones.
- **The songs come from playlists,** so they are not a random sample of all music.
- **"Hit" is our definition** (popularity of 60 or more). A different cut-off would change the numbers.

## Questions you may get

**Why not just predict the popularity number?**
A yes/no answer matches the decision a label makes (promote or not), and it is easier to explain what a mistake costs.

**Why is precision "only" 53%?**
Because hits are rare (23%) and partly depend on things not in the data, such as marketing, timing and luck. 53% is more than double random picking, and for the songs the model is most confident about it reaches 87%.

**How do you know the model is not cheating?**
Three things: each song appears only once, so no song is in both training and test; the popularity score and the playlist counts were removed from the inputs; and everything "learned" (artist hit rates, outlier limits, scaling) was learned from training data only.

**Why did XGBoost win?**
It can combine clues (for example "an EDM remix by a little-known artist") in ways a simple formula cannot. The gap to the simpler models is modest, though: logistic regression already reaches 0.557.

**What would you do with more time?**
Add outside information about artists (followers, past chart positions), test on songs released after the training period, and try lyrics or the raw audio.
