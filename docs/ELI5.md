# The project, explained simply

A plain-language guide to what we built and why, for presenting in class. Each section follows one step of the project brief.
Words in **bold** are the technical terms you may be asked about; the sentence around them is the simple version.

## The one-minute version

We taught a computer to guess whether a song is a **hit**.

We gave it about 25,000 Spotify songs. For each song it could see things like who the artist is, what kind of music it is, when it came out, and how the song sounds (loud, danceable, instrumental and so on). It could not see how popular the song is, because that is the answer it has to guess.

After practising on 20,000 songs, it was tested on 5,000 songs it had never seen. If you ask it for the 5% of songs it is most sure about, **85 out of 100 are real hits**. Picking songs at random, only 24 out of 100 would be.

**Why it matters:** a record label gets far more songs than it can promote. A tool that ranks songs by their chance of becoming a hit tells them where to look first.

## The data

- **Where it is from:** a public Kaggle dataset, "30,000 Spotify Songs".
- **Size:** 32,833 rows and 23 columns.
- **What is in it:** song name, artist, album, release date, the playlist the song was found in (with its genre and subgenre), a popularity score from 0 to 100, and 12 numbers Spotify computes from the audio (danceability, energy, loudness, tempo and others).
- **What a "hit" means here:** a popularity score of 60 or more. About 1 song in 4 qualifies (24%).

## Step 1: Data preparation ("tidy the table")

*Notebook 1.*

**The problem.** Each row in the file was a song *inside a playlist*. A song that sits in 8 playlists appeared 8 times. Some songs also appeared several times under different IDs (single, album version, re-release).

**Think of it like this:** a class list where popular kids are written down once for every club they belong to. Before counting anything, you need each kid once.

**What we did**
- Squashed the table to **one row per song**: 32,833 rows became 24,788 songs. Versions of the same song (a remaster, a radio edit, the same title with "feat." added) count as one song, and we kept the most popular version.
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
- **The kind of music says a lot.** 32% of pop songs are hits but only 11% of EDM songs. By subgenre it ranges from 5% to 44%.
- **The artist says a lot.** Songs by artists with one song in the data are hits 11% of the time; for artists with five or more songs it is 33%.
- **A trap.** Songs in many playlists are almost always hits (91% of songs in five or more playlists). But songs get added to playlists *because* they are popular. Using that to predict popularity is like predicting who won the race by checking who is holding the trophy. We set those columns aside (more in Step 6).

## Step 3: Data cleansing ("fix or remove the broken bits")

*Notebook 2.*

- **Missing values:** 4 songs had no name and no artist. You cannot guess a name, so we removed them.
- **Impossible values:** 2 songs had values that cannot be real (a tempo of zero, a "song" a few seconds long). Removed.
- **Messy dates:** the release date came in three formats (full date, year and month, year only). We converted them all to real dates. One hidden trap: when only the year is known, the date is often stored as 1 January. Far too many songs were "released on 1 January", so we treat those as year-only too.
- **Outliers** (extreme values): a few songs are very long or very quiet. We did not delete them. We **capped** them: anything beyond the top or bottom 1% is pulled back to that limit. Like saying "anything over 8 minutes counts as 8 minutes", so one strange song cannot distort the model.
- Columns where most values are near zero with a long tail (for example speechiness) got a **log transform**, which squeezes the tail a little.

## Step 4: Categorical encoding ("turn words into numbers")

*Notebook 2.*

A model only understands numbers, so words like "pop" must be converted. We chose a method per column:

| Column | Method | Simple explanation |
|---|---|---|
| Genre (6 values) | **One-hot encoding** | One yes/no column per genre: "is it pop?", "is it rock?" |
| Musical key (12 values) | **One-hot encoding** | Same idea. The key is a label, not an amount. |
| Release month (12 months, plus "unknown") | **One-hot encoding** | A month is a label too: December is next to January, not far from it. |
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

Some of these worked well: songs with a featured artist are hits 39% of the time (23% otherwise), and remixes only 12% (25% otherwise).

## The train / test split ("practice questions and a sealed exam")

*Notebook 2.*

We split the songs: **80% for training** (19,825 songs) and **20% for testing** (4,957 songs).

The test set is a sealed exam. The model never sees it while learning, and we do not look at it while making decisions. We open it once, at the very end. If we peeked and adjusted, the final score would be too optimistic.

## Step 6: Feature selection ("keep only the useful clues")

*Notebook 3.*

More columns is not always better. We measured each feature's usefulness in three ways:

1. A **penalty model** (L1 / Lasso): a model that pays a price for every feature it uses, so it drops the useless ones.
2. **Permutation importance:** shuffle one column so it becomes nonsense and see how much worse the model gets. No change means the column was not helping.
3. **SHAP:** measures how much each feature pushes each individual prediction up or down.

**Result:** all three agreed on the top three: the artist, the subgenre and the song's age. Five features did nothing and were removed. 23 of 28 features remain.

**The trap from Step 2:** adding the "number of playlists" columns would raise the score from 0.61 to 0.71. We left them out on purpose, because a label deciding whether to promote a new song does not know yet how many playlists it will be in.

## Step 7: Scaling ("put everything on the same ruler")

*Notebook 3.*

Tempo runs from about 50 to 200. Danceability runs from 0 to 1. Some models think big numbers are more important. **Standardization** rescales every column to the same range (average 0, spread 1).

We used it for logistic regression, which needs it. Tree-based models only ask questions like "is tempo above 120?", so the scale makes no difference to them.

## Step 8: Modeling setup ("how we check our work")

*Notebook 3.*

We used **5-fold cross-validation**: cut the training data into 5 parts, train on 4, check on the 5th, and repeat so that each part is the checker once. Averaging 5 scores is more trustworthy than a single check.

**How we score.** Only 24% of songs are hits, so **accuracy** is misleading: a model that always says "not a hit" is right 76% of the time and useless. We used:
- **Precision:** of the songs the model called hits, how many really are?
- **Recall:** of the real hits, how many did the model find?
- **F1:** a single number balancing the two.
- **PR-AUC** (our main score): summarises precision and recall together. A random guesser gets 0.24; perfect is 1.0.
- **ROC-AUC:** the chance the model ranks a random hit above a random non-hit. Random is 0.5; perfect is 1.0.

## Step 9: Model selection and tuning ("pick the best student, then coach them")

*Notebook 3.*

We tried four models:

| Model | Simple explanation | PR-AUC (cross-validation) |
|---|---|---|
| Baseline | Ignores the song and always guesses the average | 0.238 |
| Logistic regression | Adds up weighted clues: a simple formula | 0.557 |
| Random forest | Hundreds of decision trees that vote | 0.604 |
| **XGBoost** | Trees built one after another, each fixing the previous one's mistakes | **0.611** |

**Fine tuning:** each model has settings (how many trees, how deep, how fast to learn). We tried random combinations (**random search**) and kept the best, judged by cross-validation only. Tuning helped just a little (0.607 to 0.611 for XGBoost), which tells us the limit is the information in the data, not the settings.

**Decision threshold:** the model gives a probability, for example "31% chance of a hit". We chose to call it a hit when the probability is above 0.24, the value that best balances precision and recall.

**An honesty check:** how does it do on artists it has never seen? Worse: PR-AUC falls from 0.611 to 0.469. That is still twice as good as guessing, but it shows the model leans on the artist's history.

## Step 10: Evaluation ("open the sealed exam")

*Notebook 3.*

With everything decided, we ran the model once on the 4,957 test songs.

| Score | Test result | Meaning |
|---|---|---|
| PR-AUC | 0.640 | Random guessing gives 0.238 |
| ROC-AUC | 0.836 | Ranks a hit above a non-hit 84% of the time |
| Precision | 0.525 | About half the songs it calls hits are hits (random: 24%) |
| Recall | 0.684 | It finds about two thirds of all hits |
| F1 | 0.594 | Balance of the two |

- The test scores are about the same as the cross-validation scores, so the model did not just memorise the practice data (no **overfitting**).
- **As a ranking tool:** in its top 5% of songs, 85% are hits. In its top 10%, 75%.
- **What it learned:** who the artist is matters most, then the subgenre, then the song's age. For the sound itself: hits are rarely instrumental, tend to be loud and danceable, and remixes do worse.

## Step 11: Deployment

Not required for this project, so we did not do it.

## Step 12: Documentation

- Four notebooks with explanations in every section; each runs from top to bottom with "Run All".
- A project overview document, a presentation and this guide.
- A README that explains how to get the data, and a `requirements.txt` listing the libraries.

## Notebook 4: everything else from the course ("we tried the other tools too")

The first three notebooks follow the project brief. The fourth takes every other method we learned and tries it on the same songs.
The rules stay the same: practice songs only, five-pile quizzes, and the sealed exam stays sealed.
The short answer is that **none of them beat our model**, and several show why our choices were sensible.

- **Hypothesis tests.** A test asks "could this difference be luck?". Hits and other songs do sound different, and it is not luck, but the differences are tiny. Genre makes a bigger difference.
- **Isolation Forest (anomaly detection).** It finds the "odd ones out" by looking at all sound numbers together. The odd ones are quiet, instrumental tracks. Taking them out of the practice set changed nothing, so we left them in.
- **Smarter ways to fill holes (imputation).** Our data has no holes. So we made a game: hide some numbers on purpose and see which method guesses them back best. Guessing from similar songs (KNN) or from the other columns (iterative) is much better than writing in the average.
- **More models.** A single decision tree, extra trees, K-nearest neighbours, Naive Bayes and a support vector machine. Scores run from 0.50 to 0.60. XGBoost stays first with 0.611. One tree scores 0.52 and 300 trees voting score 0.60, which shows why "many trees" works.
- **Grid search.** Instead of trying random settings, try every combination on a small list. It improved the single tree and KNN a little.
- **Out-of-bag score.** A random forest can mark itself using the songs each tree did not see. Handy, but here it was a bit too generous compared with our five-pile quiz, so we trust the quiz.
- **Fixing the imbalance (class weights, over-sampling, under-sampling, SMOTE).** Hits are rare, so you can copy hits, drop non-hits, or invent new fake hits (SMOTE) to even things up. The model did not get better at ranking songs. It only became more willing to say "hit", which is what we already do by lowering the cut-off to 0.24.
- **PCA.** A way to squash ten sound numbers into fewer. Two squashed numbers keep only 37% of the information, and the model gets worse, so we kept the originals.
- **K-means clustering.** Let the computer group songs by sound without telling it the answer. The groups are blurry. One group stands out: instrumental dance tracks, where only 7% are hits.
- **Text mining.** Let the computer read every word in the titles. It learned that "mix", "edit" and "live" are bad signs and "feat" plus a famous name is a good sign. We had already made those clues by hand, so adding all the words did not help.
- **Regression.** Instead of yes/no, predict the exact popularity number. It misses by about 17 points on average, which is not much better than always guessing the average. Asking the yes/no question directly works better.
- **Time series.** Line the songs up by release month. There are far more recent songs (because playlists prefer new music), and trying to forecast next year's count fails badly. The useful part, how old a song is, is already a clue in our model.

**If asked "why didn't you use X in the final model?"**: we tried it in notebook 4, measured it the same way, and it did not improve the result.

## Did the models need running and iterations?

Yes. A model knows nothing until it is trained, and training means running code over the songs. The repeating happens at three levels:

| Level | What repeats | In our project |
|---|---|---|
| Inside one model | The model improves itself step by step | XGBoost builds 564 small trees one after another, each fixing the mistakes of the ones before. Logistic regression nudges its weights until they stop changing. A random forest builds 300 separate trees. KNN and Naive Bayes do not iterate. |
| Cross-validation | Every model is trained 5 times, each checked on a different fifth of the practice songs | Every "practice quiz" score is the average of 5 trainings |
| Tuning | Many versions of the same model with different settings | Random search: 40 versions of XGBoost, 15 of the random forest, 15 of logistic regression. Grid search: 24 versions of the tree, 12 of KNN. Each version takes the 5 quizzes. |

- Notebook 3 trains a model about 450 times (350 of them are the tuning: 70 versions x 5) and takes about 3 minutes. Notebook 4 trains about 350 times and takes about 1 minute. Both were timed on a desktop PC with 24 processor cores; a laptop will be slower.
- **The final model is trained once**, on all 19,825 practice songs, after every choice is fixed. Almost all the running time goes into choosing.
- **The sealed exam (test set) is used once.** None of the repeated runs touch it.
- The random choices use a fixed seed, so running the notebooks again gives the same numbers.
- No graphics card or long training is needed. That would be deep learning, which the project does not use.

## What to say about the limits

- **It predicts popularity, not quality,** and popularity was measured at one moment (early 2020).
- **Fame matters more than sound.** The model is much better for known artists than for new ones.
- **The songs come from playlists,** so they are not a random sample of all music.
- **"Hit" is our definition** (popularity of 60 or more). A different cut-off would change the numbers.

## Questions you may get

**Why not just predict the popularity number?**
A yes/no answer matches the decision a label makes (promote or not), and it is easier to explain what a mistake costs.

**Why is precision "only" 52%?**
Because hits are rare (24%) and partly depend on things not in the data, such as marketing, timing and luck. 52% is more than double random picking, and for the songs the model is most confident about it reaches 85%.

**How do you know the model is not cheating?**
Three things: each song appears only once (versions of the same song are merged), so no song is in both training and test; the popularity score and the playlist counts were removed from the inputs; and everything "learned" (artist hit rates, outlier limits, scaling) was learned from training data only.

**Why did XGBoost win?**
It can combine clues (for example "an EDM remix by a little-known artist") in ways a simple formula cannot. The gap to the simpler models is modest, though: logistic regression already reaches 0.557, and the random forest (0.604) is within the margin of error of XGBoost.

**What would you do with more time?**
Add outside information about artists (followers, past chart positions), test on songs released after the training period, and try lyrics or the raw audio.
