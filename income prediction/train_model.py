import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib, os, json
import streamlit as st

def train_model(uploaded_file_path):
    print("Training started...")

    # Load dataset
    df = pd.read_csv(uploaded_file_path)
    print("Dataset loaded successfully")

    # Ensure 'Income' column exists
    if 'Income' not in df.columns:
        raise ValueError("The dataset must contain an 'Income' column.")

    # Handle missing values
    df = df.dropna(subset=['Income'])
    if 'Expenses' in df.columns:
        df['Expenses'] = df['Expenses'].fillna(df['Expenses'].mean())
    else:
        df['Expenses'] = 0

    # Process Date column if present
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df['Month'] = df['Date'].dt.month
        df['DayOfWeek'] = df['Date'].dt.dayofweek
    else:
        df['Month'] = 0
        df['DayOfWeek'] = 0

    # Identify and encode Product/Category column
    cat_col = None
    for col in df.columns:
        if "product" in col.lower() or "category" in col.lower():
            cat_col = col
            break

    if cat_col:
        le = LabelEncoder()
        df["Category_Encoded"] = le.fit_transform(df[cat_col].astype(str))
    else:
        df["Category_Encoded"] = 0
        le = None

    # Define features and target
    feature_cols = ["Expenses", "Month", "DayOfWeek", "Category_Encoded"]
    X = df[feature_cols]
    y = df["Income"]

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # Grid Search for best model
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    rf = RandomForestRegressor(random_state=42)
    grid = GridSearchCV(rf, param_grid, cv=3, scoring="r2", n_jobs=-1)
    grid.fit(X_train, y_train)

    # Get best model
    best_rf = grid.best_estimator_
    y_pred = best_rf.predict(X_test)

    # Display performance metrics
    print("Model Performance:")
    print(f"R² Score: {r2_score(y_test, y_pred):.3f}")
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.3f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")

    # Save model and metadata
    os.makedirs("model", exist_ok=True)
    joblib.dump(best_rf, "model/model.pkl")

    if le:
        joblib.dump(le, "model/encoder.pkl")

    with open("model/feature_meta.json", "w") as f:
        json.dump({"features": feature_cols}, f, indent=4)

    print("Model and metadata saved successfully.")


# Run manually for testing
if __name__ == "__main__":
    train_model(r"C:\mca\income prediction\Clothing_Store_800rows.csv")
