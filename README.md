# scikit-learn models

This repo collects small, focused examples of classic ML with scikit-learn: classification, regression, and clustering. Each folder is a self-contained script or mini-app with minimal setup.

## Quick start

Use a virtual environment and install the pinned dependencies.

```powershell
# Clone
git clone https://github.com/MERC13/sci-kit-models.git
cd sci-kit-models

# Create & activate venv (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate

# Install deps
pip install -r requirements.txt
```

Then open any folder below and follow its README for run steps.

## What’s inside

| Project | Task | Model |
|---|---|---|
| [Bank marketing](banking%20example/) | Predict who opens a deposit | Several classifiers, compared in pipelines |
| [K-means clustering](K-Means-Clustering/) | Group breast cancer samples and Palmer penguins | K-means |
| [KNN](KNN/) | Classify wines | K-nearest neighbours |
| [Naive Bayes](Naive-Bayes/) | Sort 20 Newsgroups posts by topic | Multinomial NB on TF–IDF |
| [Random forest](Random-Forest/) | Predict Titanic survival | Random forest |
| [UFO sightings](Regression/ufos/) | Predict a sighting's country in a small web app | Logistic regression, Flask |
| [Cuisine recommender](SVM/cuisinerecommender/) | Guess a cuisine from its ingredients, in the browser | Linear SVM, exported to ONNX |

See each folder’s README for: dataset, how to run, and outputs/screens.

## Notes

- Python 3.10+ recommended. Datasets fetched via scikit-learn or seaborn will download on first run.
- Some examples visualize with matplotlib/seaborn; running in a headful environment is recommended.

