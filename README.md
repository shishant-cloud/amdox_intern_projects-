# Healthcare Recommendation System

A machine learning project that predicts diseases from patient vitals and generates personalized recommendations — medicines, hospitals, and similar patient cases — using a mix of classical ML, recommender systems, and deep learning.

Built as a single Google Colab notebook. No real patient data is used; the dataset is generated synthetically inside the notebook.

## What it does

- Cleans data (missing values, duplicates) and handles outliers (IQR + Z-score)
- Explores the data with 25+ charts (distributions, correlations, vitals by diagnosis, hospital and time trends)
- Predicts disease from patient vitals using Logistic Regression, Random Forest, XGBoost, and Gradient Boosting
- Recommends medicine based on diagnosis, age, and gender
- Recommends similar patient cases with content-based filtering (TF-IDF + cosine similarity)
- Recommends hospitals with collaborative filtering (SVD)
- Combines the two into a hybrid recommender
- Runs sentiment analysis on patient reviews (NLTK VADER)
- Trains a neural network recommender (embeddings, Keras)
- Builds a graph-based recommender (NetworkX) over patients, diseases, and medicines
- Pulls it all together in an interactive Plotly dashboard

## Repo structure

```
.
├── Healthcare_Recommendation_System.ipynb   # the full notebook
└── README.md
```

## Running it

1. Open the notebook in Google Colab (or upload it to your own Colab account).
2. Run Section 2, "Install Required Libraries" — it installs TensorFlow, scikit-surprise, XGBoost, WordCloud, and NLTK. Let it finish before moving on.
3. Run the remaining cells top to bottom.

A full run takes about 5–10 minutes depending on the hardware Colab assigns. The deep learning section is the slowest part.

To use your own data instead of the synthetic dataset, swap the dataset-generation cell in Section 4 for a `pd.read_csv(...)` call. Keep the column names the same (Age, Gender, Blood_Pressure, Glucose_Level, Diagnosis, Medicine, Hospital, Review_Text, Rating, etc.) and everything downstream will work unchanged.

## Notes

- This is an academic project built on synthetic data. It is not a medical device and shouldn't be used for real diagnosis or treatment decisions.
- Every model section prints its own metrics (accuracy, F1, RMSE, etc.), so results can be compared without re-running anything.


