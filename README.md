# Play Store Feedback Analytics

## Question
Which app characteristics and customer complaints are most associated with low Google Play ratings, and which pain points should a company fix first?

## Dataset
[Google Play Store Apps](https://www.kaggle.com/datasets/lava18/google-play-store-apps) (Kaggle). One row in the app table is one app; one row in the review table is one user review. Snapshot from August 2018.

## Live dashboard
<https://jcp-final-10-uf4xnzbr6ajqstwes9jb6d.streamlit.app/>

## Approach
1. Clean and merge app and review data (pandas)
2. EDA: granularity, temporality, faithfulness, 6 visualizations
3. Features: one-hot, log transforms, ratio, days since update
4. Regex theme tags on reviews (usability, bugs, performance, pricing, ads)
5. Models: constant baseline, logistic regression, KNN, decision tree, random forest
6. Evaluation: train/validation/test split, 5-fold CV tuning, test set used once
7. Random forest feature importance
8. Streamlit dashboard

## How to run
```
git clone <repo-url>
cd <repo>
pip install -r requirements.txt
```
Download the two CSVs from Kaggle into `data/raw/`, then run from the repo root:
```
python notebooks/01_cleaning_eda.py
python notebooks/02_modeling.py
streamlit run app.py
```
The scripts use `# %%` cells, so they also run cell by cell in VS Code.

## Repo layout
```
notebooks/   cleaning + EDA, modeling
src/         shared feature code
data/        raw (ignored) and processed
outputs/     model results, feature importances
models/      saved model
app.py       Streamlit dashboard
```

## Team
Olivia, Aryaanshi, Katelyn
