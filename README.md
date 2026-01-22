# Predicting Airbnb Listing Prices Across Cities

This project implements and extends the Stanford CS229 paper  
**"Predicting Airbnb Listing Price Across Different Cities"**  
using real Airbnb datasets from **New York City, Paris, and Berlin**.

📄 **Reference Paper**:  
https://cs229.stanford.edu/proj2019aut/data/assignment_308832_raw/26647491.pdf

---

## 📌 Project Overview

The goal of this project is to predict Airbnb listing prices and analyze how well models trained on one city generalize to other cities.

Key tasks include:
- Feature engineering for **numeric, categorical, text, and list-like features**
- Price normalization using **log1p** and **square-root transformations**
- Training multiple regression models
- **Cross-city transfer learning** (NYC → Berlin, NYC+Paris → Berlin)

---

## 🗂️ Datasets Used

- **New York City**: `AB_NYC_2019.csv`
- **Paris**: `calendar.csv`
- **Berlin**: `Airbnb Berlin.csv`

⚠️ Datasets are **not included** in the repository due to size and licensing.  
Update file paths in the script before running.

---

## ⚙️ Features & Preprocessing

- **Numeric Features**
  - Mean imputation
  - Fee-related features filled with `0`
  - Standard scaling
  - Correlation-based feature dropping

- **Categorical Features**
  - Missing value handling
  - One-hot encoding

- **Text Features**
  - TF-IDF (unigrams + bigrams)
  - Truncated SVD for dimensionality reduction

- **List-like Features** (e.g., amenities)
  - Tokenization via `CountVectorizer`
  - Dimensionality reduction using SVD

- **Date Features**
  - Missing dates filled with mean date
  - Converted to "days since earliest date"

---

## 🧠 Models Implemented

- **XGBoost Regressor** (fallback to Histogram Gradient Boosting)
- **Neural Network (MLPRegressor)**
- **Random Forest Regressor**
- **Linear Regression**
- *(Optional)* K-Nearest Neighbors

---

## 🔁 Experiments Performed

### 1. NYC Training & Evaluation
- Train/Validation/Test split: **70 / 20 / 10**
- Evaluate using **R² Score** and **Mean Squared Error**

### 2. Cross-City Transfer Learning
- Train on **NYC**, test on **Berlin**

### 3. Combined City Training
- Train on **NYC + Paris**, test on **Berlin**

---

## 📊 Evaluation Metrics

- **R² Score**
- **Mean Squared Error (MSE)**

Results are printed directly to the console during execution.

---

## 🚀 How to Run

1. Install dependencies:
```bash
pip install numpy pandas scikit-learn xgboost
```

2. Update dataset paths in the script:
```python
NYC_PATH = "path/to/AB_NYC_2019.csv"
BERLIN_PATH = "path/to/Airbnb_Berlin.csv"
PARIS_PATH = "path/to/calendar.csv"
```

3. Run the script:
```bash
python airbnb_price_prediction.py
```

---

## 🧪 Configuration Options

You can control speed and complexity using flags in the script:

```python
FAST_MODE = True
USE_INTERACTIONS = False
RUN_KNN = False
```

---


## 📌 Notes

- The project closely follows the Stanford paper while adapting it to modern scikit-learn pipelines.
- Designed for **scalability and reproducibility**.
- Suitable for academic evaluation and ML experimentation.

---

## 📜 License

This project is for **academic use only**.