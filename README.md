# 🎓 Student GPA Predictor

A machine learning web app that predicts a student's **GPA (0.0 – 4.0)** from study habits, attendance, parental support, and extracurricular involvement — built with **Scikit-learn** and deployed with **Streamlit**.

🔗 **Live Demo:** https://student-s-gpa-prediction-website-j8ypeczwhheq24vf2yrss2.streamlit.app/

---

## 📌 Overview

This project explores how behavioral and demographic factors influence academic performance, then turns the best-performing model into an interactive prediction tool. Users can either:

- ✍️ **Manually enter** a student's profile to get an instant GPA prediction, or
- 📁 **Upload a CSV** of multiple students for batch predictions with downloadable results

---

## ✨ Features

- 🎨 Clean, modern UI with gradient styling, metric cards, and a GPA gauge chart
- 🔮 Real-time single-student prediction with letter-grade feedback (A–F)
- 📊 Batch prediction from CSV upload with summary stats and distribution chart
- ⬇️ Downloadable prediction results as CSV
- ⚡ Cached model loading for fast repeat predictions
- 📱 Responsive 3-column layout for manual input

---

## 🧠 Model Details

| Detail | Value |
|---|---|
| **Task** | Regression (predicting continuous GPA) |
| **Algorithm** | Linear Regression |
| **Test R² Score** | 0.953 |
| **Test MAE** | 0.155 |
| **Test RMSE** | 0.197 |
| **Features used** | 12 (see below) |

### Why Linear Regression?
Three models were benchmarked — **Linear Regression**, **Random Forest**, and **Gradient Boosting**. Linear Regression came out on top on every metric, indicating GPA in this dataset follows a largely linear relationship with the input features rather than needing complex non-linear interactions.

| Model | R² | MAE | RMSE |
|---|---|---|---|
| 🥇 Linear Regression | **0.953** | 0.155 | 0.197 |
| 🥈 Gradient Boosting | 0.947 | 0.164 | 0.209 |
| 🥉 Random Forest | 0.929 | 0.188 | 0.242 |

---

## 📂 Repository Structure

```
├── app.py                        # Streamlit application
├── GPA_Prediction_Analysis.ipynb # Full EDA + model comparison notebook
├── save_model.py                 # Script to train & pickle the final model
├── gpa_model.pkl                 # Trained Linear Regression model
├── feature_columns.pkl           # Exact feature order required for prediction
├── requirements.txt              # Python dependencies
└── Student_performance_data__.csv# Source dataset
```

---

## 📋 Features Used for Prediction

| Feature | Description |
|---|---|
| `Age` | Student age (15–18) |
| `Gender` | Male / Female |
| `Ethnicity` | Ethnic group category |
| `ParentalEducation` | Highest parental education level |
| `StudyTimeWeekly` | Hours studied per week |
| `Absences` | Number of absences per term |
| `Tutoring` | Whether the student receives tutoring |
| `ParentalSupport` | Level of parental support (None → Very High) |
| `Extracurricular` | Participation in extracurricular activities |
| `Sports` | Participation in sports |
| `Music` | Participation in music activities |
| `Volunteering` | Participation in volunteering |

> ⚠️ `GradeClass` was intentionally excluded from the model — it's a category derived directly from GPA, and including it would cause data leakage.

---

## 🚀 Running Locally

```bash
# 1. Clone the repository
git clone https://github.com/bishaltamang145/<repo-name>.git
cd <repo-name>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501` 🎉

---

## ☁️ Deploying on Streamlit Community Cloud

1. Push this repo to GitHub (include `app.py`, `requirements.txt`, `gpa_model.pkl`, `feature_columns.pkl`)
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your GitHub account
3. Select this repo → set main file path to `app.py` → **Deploy**

> 🔧 **Version note:** `scikit-learn==1.8.0` is pinned in `requirements.txt` to exactly match the version the model was trained/pickled with. Using a mismatched sklearn version on the cloud can cause the `.pkl` file to fail loading.

---

## 🛠️ Tech Stack

- 🐍 Python
- 🤖 Scikit-learn (Linear Regression)
- 🐼 Pandas / NumPy
- 📉 Matplotlib / Seaborn
- 🎈 Streamlit

---

## 📈 Future Improvements

- 🔍 Hyperparameter tuning with `GridSearchCV`
- 🧩 SHAP values for deeper model interpretability
- 🌐 Multi-model toggle in the app (let users compare Linear Regression vs Random Forest predictions)
- 📊 Cross-validation for more robust performance estimates

---

## 👤 Author

**Bishal Tamang**

---
