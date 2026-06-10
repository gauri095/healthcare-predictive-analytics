# Healthcare Predictive Analytics

## Objective

Predict diabetes risk using machine learning.

## Dataset

Pima Indians Diabetes Dataset

## Features

- Data Cleaning
- Data Normalization
- EDA
- Random Forest Classification
- Feature Importance Analysis
- SHAP Explainability
- Streamlit Dashboard

## Run Project

### Step 1

```bash
pip install -r requirements.txt
```

### Step 2

```bash
python src/preprocessing.py
```

### Step 3

```bash
python src/train.py
```
### Step 4

```bash
python src/predict.py
```

### Step 5

```bash
streamlit run src/dashboard.py
```

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

## Ethical Considerations

- Remove patient identifiers
- Protect privacy
- Avoid bias
- Human oversight required