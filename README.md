Absolutely! Based on your notebook, ML workflow, and Streamlit app, here’s a **detailed and professional README.md** for your `Telecom_churn_prediction` project. It explains the project end-to-end, covering dataset, preprocessing, model training, evaluation, deployment, and usage.

---

# Telecom Churn Prediction

A professional **Machine Learning project** to predict customer churn in the telecom industry. This project includes **data preprocessing, feature selection, training multiple ML models, model evaluation**, and a **Streamlit-based web app** for interactive churn prediction.

---

## Project Overview

Customer churn is a critical problem for telecom companies. Predicting churn allows businesses to proactively retain customers and improve revenue.  

This project provides:

- **Churn prediction models** using supervised machine learning.
- **Evaluation metrics** to compare models (Accuracy, ROC-AUC, F1-Score).
- **Streamlit web application** for interactive customer risk prediction.
- **Default values and realistic inputs** for quick predictions.

---

## Project Structure

```

Telecom_churn_prediction/
│
├── app.py                           # Streamlit dashboard for prediction
├── best_model_Logistic Regression.pkl  # Trained Logistic Regression model
├── best_model_Random Forest.pkl     # Trained Random Forest model
├── Churn_pred_pipeline.py           # Preprocessing pipeline and helper functions
├── Churn_pred.ipynb                 # Jupyter notebook with EDA, model training, and evaluation
├── Telco_customer_churn.xlsx
├── .gitignore
├── requirements.txt
├── problem_statement      
└── README.md                        # Project documentation

````

---

## Dataset

The dataset `Telco_customer_churn.xlsx` contains customer information including:

- Customer demographics: Gender, Senior Citizen, Partner, Dependents
- Account information: Contract, Tenure, Payment Method
- Services used: Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device Protection, Tech Support, Streaming TV, Streaming Movies
- Charges: Monthly Charges, Total Charges
- Churn information: Churn Label, Churn Value, Churn Score

**Preprocessing steps in the project:**

- Dropping unnecessary columns (CustomerID, State, Zip Code, etc.).
- Encoding categorical variables using Label Encoding.
- Handling missing values in `Total Charges`.
- Selecting **best predictive features** based on correlation and domain knowledge:
  - `Churn Score`, `Contract`, `Tenure Months`, `Online Security`, `Tech Support`, `Dependents`, `Total Charges`, `Online Backup`

---

## Machine Learning Models

The project implements and evaluates multiple models:

| Model                     | Description                                                  |
|----------------------------|--------------------------------------------------------------|
| Logistic Regression        | Linear model for binary classification                        |
| Random Forest              | Ensemble of decision trees with bagging                      |
| Decision Tree              | Single decision tree                                         |
| Gradient Boosting          | Ensemble of weak learners using boosting                     |
| K-Nearest Neighbors (KNN)  | Instance-based learning                                       |
| Support Vector Classifier  | Maximum-margin classifier with probability estimates         |

**Evaluation metrics used:**

- **Accuracy:** Proportion of correctly predicted samples
- **ROC-AUC:** Measures ability to distinguish churn vs non-churn
- **F1-Score:** Harmonic mean of precision and recall

Models are trained using an **80/20 train-test split** and compared to select the best-performing model.  

---

## Streamlit Web Application (`app.py`)

The Streamlit app provides an **interactive interface** for predicting churn:

### Features:

- Minimalistic, professional UI.
- Input fields for key features with **default values based on dataset medians**.
- Prediction of **churn probability** using the trained ML model.
- Gauge visualization to indicate **risk level**:
  - `>50%` probability → High risk
  - `<=50%` probability → Low risk

### Inputs:

- `Churn Score`
- `Contract Type` (Month-to-month, One Year, Two Year)
- `Tenure Months`
- `Total Charges`
- `Online Security` (No, Yes, Unknown)
- `Tech Support` (No, Yes, Unknown)
- `Online Backup` (No, Yes, Unknown)
- `Dependents` (No, Yes)

**Default Values:**  
These default values are calculated from the dataset medians and provide realistic starting points for predictions.

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/VivekSonawane7/Telecom_churn_prediction.git
cd Telecom_churn_prediction
````

2. (Optional) Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

**Dependencies include:**

* Python 3.9+
* pandas
* numpy
* scikit-learn
* streamlit
* plotly
* joblib

---

## Running the Application

```bash
streamlit run app.py
```

* The app opens in your default browser.
* Navigate to the **Risk Predictor** section.
* Input customer details or use default values.
* View the **churn probability score** and risk assessment.

---

## Model Training (`Churn_pred.ipynb`)

The notebook contains:

1. **Exploratory Data Analysis (EDA)** – Understand data distribution, correlations, and descriptive statistics.
2. **Preprocessing** – Handling missing values, encoding categorical features, feature selection.
3. **Model Training & Comparison** – Train multiple models and compare their performance.
4. **Model Selection** – Save the best-performing model as `.pkl` for deployment.

**Training Pipeline (`Churn_pred_pipeline.py`):**

* Contains reusable functions for preprocessing input features.
* Allows integration of new models for prediction.

---

## Notes

* The **best-performing model** can be changed by updating the `.pkl` file in `app.py`.
* Default input values in the Streamlit app are calculated from the **median of the dataset** for realistic predictions.
* The dashboard is designed to be **simple, practical, and user-friendly**.

---

**Author:** Vivek Pradip Sonawane
**Project:** Telecom Churn Prediction Dashboard
