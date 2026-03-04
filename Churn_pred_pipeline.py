# telco_churn_pipeline.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import joblib

def main():
    # Load dataset
    df = pd.read_excel('Telco_customer_churn.xlsx')

    # Drop irrelevant columns
    df = df.drop(['CustomerID', 'Count', 'Country', 'State', 'Zip Code', 'Churn Reason', 'Lat Long'], axis=1)

    # List of categorical columns to encode
    categorical_cols = ['Gender', 'Senior Citizen', 'Partner', 'Dependents', 'Phone Service',
                        'Multiple Lines', 'Internet Service', 'Online Security', 'Online Backup',
                        'Device Protection', 'Tech Support', 'Streaming TV', 'Streaming Movies',
                        'Contract', 'Paperless Billing', 'Payment Method', 'Churn Label']

    # Encode categorical features
    le = LabelEncoder()
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col])

    # Handle missing or invalid Total Charges
    df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
    df['Total Charges'].fillna(df['Total Charges'].mean(), inplace=True)

    # Define features and target
    best_features = [
        'Churn Score', 'Contract', 'Tenure Months', 'Online Security',
        'Tech Support', 'Dependents', 'Total Charges', 'Online Backup'
    ]

    X = df[best_features]
    y = df['Churn Label']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Define models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=10, min_samples_split=10, min_samples_leaf=5, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=10, min_samples_leaf=5, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'SVM': SVC(probability=True, random_state=42)
    }

    results = []
    best_model = None
    best_roc_auc = 0
    best_model_name = ""

    # Train and evaluate models
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        results.append({
            'Model': name,
            'Accuracy': acc,
            'ROC-AUC': roc,
            'F1-Score': f1
        })

        # Save the best model based on ROC-AUC
        if roc > best_roc_auc:
            best_roc_auc = roc
            best_model = model
            best_model_name = name

    # Display results
    results_df = pd.DataFrame(results).sort_values(by='ROC-AUC', ascending=False)
    print("\nModel Comparison:")
    print(results_df)

    print(f"\nBest Model: {best_model_name} with ROC-AUC: {best_roc_auc:.4f}")

    # Save the best model
    joblib.dump(best_model, f'best_model_{best_model_name}.pkl')
    print(f"Saved the best model as 'best_model_{best_model_name}.pkl'")

if __name__ == "__main__":
    main()