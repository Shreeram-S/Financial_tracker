from flask import Flask, render_template, request, redirect, send_file
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import pandas as pd
import numpy as np
from pathlib import Path
from joblib import load
import streamlit as st

app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///data.db"
db = SQLAlchemy(app)

# ---------------- Database ----------------
class Transaction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    date = db.Column(db.Date)
    type = db.Column(db.String(20))
    category = db.Column(db.String(100))
    amount = db.Column(db.Float)
    note = db.Column(db.String(200))

    def to_dict(self):
        return {
            "date": self.date,
            "type": self.type,
            "category": self.category,
            "amount": self.amount,
            "note": self.note,
        }

# ---------------- Routes ----------------
@app.route("/")
def home():
    return render_template("home.html")

# --- Transactions Page ---
@app.route("/transactions", methods=["GET", "POST"])
def transactions():
    if request.method == "POST":
        new_tx = Transaction(
            date=datetime.strptime(request.form["date"], "%Y-%m-%d"),
            type=request.form["type"],
            category=request.form["category"],
            amount=float(request.form["amount"]),
            note=request.form.get("note", "")
        )
        db.session.add(new_tx)
        db.session.commit()

    tx = Transaction.query.order_by(Transaction.date.desc()).all()
    return render_template("transactions.html", transactions=tx)


# --- Export All Transactions (Full Data) ---
@app.route("/export")
def export_data():
    try:
        tx = Transaction.query.all()
        if not tx:
            return "No data to export"

        df = pd.DataFrame([t.to_dict() for t in tx])
        df["date"] = df["date"].astype(str)

        file_path = Path("transactions_export.xlsx")
        df.to_excel(file_path, index=False)

        return send_file(file_path, as_attachment=True, download_name="Financial_Transactions.xlsx")

    except Exception as e:
        return f"Error while exporting: {e}"

# ✅ Add this new route
@app.route("/export.xlsx")
def export_xlsx():
    return export_data()


# --- Export For Prediction (4-column Monthly Summary) ---
@app.route("/export_for_prediction")
def export_for_prediction():
    tx = Transaction.query.all()
    if not tx:
        return "⚠️ No transactions found."

    df = pd.DataFrame([t.to_dict() for t in tx])
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M")

    # Separate income & expenses
    df_income = df[df["type"].str.lower() == "income"].groupby("month")["amount"].sum().reset_index(name="Income")
    df_exp = df[df["type"].str.lower() == "expense"].groupby("month")["amount"].sum().reset_index(name="Expenses")

    # Merge both
    summary = pd.merge(df_income, df_exp, on="month", how="outer").fillna(0)
    summary["Date"] = summary["month"].astype(str)
    summary["Product_Name"] = "General"
    summary = summary[["Date", "Income", "Expenses", "Product_Name"]]

    file_path = Path("transactions_for_prediction.xlsx")
    summary.to_excel(file_path, index=False)

    return send_file(file_path, as_attachment=True, download_name="Prediction_Ready_Data.xlsx")


# --- Dashboard Visualization ---
@app.route("/dashboard")
def dashboard():
    tx = Transaction.query.order_by(Transaction.date).all()
    if not tx:
        return render_template("dashboard.html", error="⚠️ No transactions yet.")

    df = pd.DataFrame([t.to_dict() for t in tx])
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M")
    df["type"] = df["type"].str.lower()
    monthly = df.groupby(["month", "type"])["amount"].sum().unstack(fill_value=0).reset_index()

    income = monthly["income"].astype(float).tolist() if "income" in monthly.columns else []
    expenses = monthly["expense"].astype(float).tolist() if "expense" in monthly.columns else []
    labels = monthly["month"].astype(str).tolist()
    future_pred = round(income[-1] * 1.05 if income else 0, 2)

    return render_template(
        "dashboard.html",
        labels=labels,
        income=income,
        expenses=expenses,
        future_pred=future_pred
    )


# --- Predict Future Income (ML Model) ---
@app.route("/predict", methods=["GET", "POST"])
def predict_income():
    result_df = None
    error = None

    if request.method == "POST":
        file = request.files.get("file")
        if not file:
            error = "⚠️ Please upload a valid Excel or CSV file."
        else:
            try:
                # Read file
                if file.filename.endswith(".csv"):
                    df = pd.read_csv(file)
                else:
                    df = pd.read_excel(file)

                # --- Prepare Data ---
                df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                df["Income"] = pd.to_numeric(df["Income"], errors="coerce").fillna(0)
                df["Expenses"] = pd.to_numeric(df["Expenses"], errors="coerce").fillna(0)
                df["Product_Name"] = df.get("Product_Name", "General").fillna("General").astype(str)
                df = df[df["Income"] > 0].sort_values("Date")

                if df.empty:
                    error = "⚠️ No usable rows found in the file."
                else:
                    df["Product_Code"] = df["Product_Name"].astype("category").cat.codes
                    df["Month"] = df["Date"].dt.month
                    df["Year"] = df["Date"].dt.year
                    df["Quarter"] = df["Date"].dt.quarter
                    df["Prev_Income"] = df["Income"].shift(1).fillna(df["Income"].mean())
                    df["Rolling_Avg_Income"] = df["Income"].rolling(window=3, min_periods=1).mean()
                    df["Profit"] = df["Income"] - df["Expenses"]
                    df["Profit_Ratio"] = (df["Profit"] / (df["Expenses"] + 1)).clip(-10, 10)

                    model = load("model.joblib")

                    # --- Predict next 3 months ---
                    last_year = df["Year"].max()
                    last_month = df["Month"].max()
                    future_months = []
                    for i in range(1, 4):
                        month = (last_month + i - 1) % 12 + 1
                        year = last_year + ((last_month + i - 1) // 12)
                        future_months.append({"Year": year, "Month": month})

                    future_df = pd.DataFrame(future_months)
                    future_df["Quarter"] = ((future_df["Month"] - 1)//3 + 1)
                    future_df["Product_Code"] = df["Product_Code"].mode()[0]
                    future_df["Expenses"] = df["Expenses"].mean()
                    future_df["Prev_Income"] = df["Income"].iloc[-1]
                    future_df["Rolling_Avg_Income"] = df["Income"].tail(3).mean()
                    future_df["Profit"] = future_df["Prev_Income"] - future_df["Expenses"]
                    future_df["Profit_Ratio"] = (future_df["Profit"] / (future_df["Expenses"] + 1)).clip(-10, 10)

                    X_cols = [
                        "Product_Code", "Month", "Year", "Quarter", "Expenses",
                        "Prev_Income", "Rolling_Avg_Income", "Profit", "Profit_Ratio"
                    ]
                    preds = model.predict(future_df[X_cols])
                    future_df["Predicted_Income"] = preds.round(2)
                    result_df = future_df[["Year", "Month", "Predicted_Income"]]

            except Exception as e:
                error = f"❌ Error: {e}"

    return render_template(
        "predict.html",
        error=error,
        tables=None if result_df is None else result_df.to_html(index=False, classes='data', border=0)
    )


# ---------------- Run ----------------
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
