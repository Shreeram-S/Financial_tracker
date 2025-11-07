import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

path = Path("C:\mca\income prediction\Clothing_Store_800rows.csv")
if not path.exists():
    print(f"File not found: {path}")
    exit()

print(f" Reading data from: {path.name}")

if path.suffix.lower() == ".csv":
    df = pd.read_csv(path)
else:
    df = pd.read_excel(path)

print("Data loaded:", df.shape)


df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Income"] = pd.to_numeric(df["Income"], errors="coerce").fillna(0)
df["Expenses"] = pd.to_numeric(df["Expenses"], errors="coerce").fillna(0)
df["Product_Name"] = df["Product_Name"].fillna("General").astype(str)
df = df[df["Income"] > 0]  
df = df.sort_values("Date")

if df.empty:
    print("No usable rows after cleaning.")
    exit()

print("After cleaning:", df.shape)


df["Product_Code"] = df["Product_Name"].astype("category").cat.codes
df["Month"] = df["Date"].dt.month
df["Year"] = df["Date"].dt.year
df["Quarter"] = df["Date"].dt.quarter
df["Prev_Income"] = df["Income"].shift(1).fillna(df["Income"].mean())
df["Rolling_Avg_Income"] = df["Income"].rolling(window=3, min_periods=1).mean()
df["Profit"] = df["Income"] - df["Expenses"]
df["Profit_Ratio"] = (df["Profit"] / (df["Expenses"] + 1)).clip(-10, 10)


X = df[[
    "Product_Code", "Month", "Year", "Quarter", "Expenses",
    "Prev_Income", "Rolling_Avg_Income", "Profit", "Profit_Ratio"
]]
y = df["Income"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f" Train size: {len(X_train)}, Test size: {len(X_test)}")

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"]
}

print(" Starting GridSearchCV (this might take a few minutes)...")

rf = RandomForestRegressor(random_state=42)
grid = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    n_jobs=-1,
    scoring="r2",
    verbose=1
)
grid.fit(X_train, y_train)

print("\n Best parameters found:")
print(grid.best_params_)

best_model = grid.best_estimator_

y_pred = best_model.predict(X_test)

r2 = r2_score(y_test, y_pred)


print("\n Tuned Model Performance:")
print(f"R² Score: {r2:.4f}")


import matplotlib.pyplot as plt

imp = pd.Series(best_model.feature_importances_, index=X.columns)
imp = imp.sort_values(ascending=True)

plt.figure(figsize=(8,5))
imp.plot(kind="barh", color="teal")
plt.title("Feature Importance in Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

last_year = df["Year"].max()
last_month = df["Month"].max()

future_months = []
for i in range(1, 4):
    month = (last_month + i - 1) % 12 + 1
    year = last_year + ((last_month + i - 1) // 12)
    future_months.append({"Year": year, "Month": month})

future_df = pd.DataFrame(future_months)
future_df["Quarter"] = ((future_df["Month"]-1)//3 + 1)
future_df["Product_Code"] = df["Product_Code"].mode()[0]
future_df["Expenses"] = df["Expenses"].mean()
future_df["Prev_Income"] = df["Income"].iloc[-1]
future_df["Rolling_Avg_Income"] = df["Income"].tail(3).mean()
future_df["Profit"] = future_df["Prev_Income"] - future_df["Expenses"]
future_df["Profit_Ratio"] = (future_df["Profit"] / (future_df["Expenses"] + 1)).clip(-10,10)

future_pred = best_model.predict(future_df[X.columns])
future_df["Predicted_Income"] = future_pred

print("\n Predicted Income for Next 3 Months:")
print(future_df[["Year", "Month", "Predicted_Income"]])

import joblib
joblib.dump(best_model, "model.joblib")
print("Model saved as model.joblib")
