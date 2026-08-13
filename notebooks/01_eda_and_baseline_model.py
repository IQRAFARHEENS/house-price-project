"""
Step 1 of the House Price Predictor project.

Run this after generating (or dropping in real) data. It walks through:
1. Loading + cleaning
2. Basic EDA (with saved plots)
3. Feature engineering
4. Train/test split
5. Baseline model (Linear Regression) vs a stronger model (Random Forest)
6. Evaluation + saving the best model

Read the print statements as you run this — they explain what's happening
and why, so you actually understand the pipeline instead of just running it.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # save plots to file instead of popping up a window
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

DATA_PATH = "data/raw_bangalore_housing.csv"
PLOTS_DIR = "notebooks/plots"
MODEL_PATH = "models/house_price_model.pkl"

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)

# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
print("=" * 60)
print("STEP 1: Loading data")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())
print("\nMissing values per column:\n", df.isnull().sum())

# ---------------------------------------------------------------------------
# 2. CLEANING
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2: Cleaning")
print("=" * 60)

# Fill missing numeric values with column median (simple, defensible choice
# for a baseline model — you can get fancier later)
for col in ["bath", "balcony", "age_years"]:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)
    print(f"Filled missing '{col}' with median = {median_val}")

# Remove obvious outliers: absurd price-per-sqft (data entry errors in the real world)
df["price_per_sqft"] = df["price_lakhs"] * 100000 / df["total_sqft"]
low, high = df["price_per_sqft"].quantile([0.01, 0.99])
before = df.shape[0]
df = df[(df["price_per_sqft"] >= low) & (df["price_per_sqft"] <= high)]
print(f"Removed {before - df.shape[0]} outlier rows based on price-per-sqft")

# ---------------------------------------------------------------------------
# 3. EDA
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 3: EDA")
print("=" * 60)

print(df.describe())

plt.figure(figsize=(8, 5))
sns.histplot(df["price_lakhs"], bins=40, kde=True)
plt.title("Distribution of House Prices (Lakhs INR)")
plt.xlabel("Price (Lakhs)")
plt.savefig(f"{PLOTS_DIR}/price_distribution.png")
plt.close()
print(f"Saved price distribution plot -> {PLOTS_DIR}/price_distribution.png")

plt.figure(figsize=(10, 6))
avg_price_by_loc = df.groupby("location")["price_lakhs"].mean().sort_values()
avg_price_by_loc.plot(kind="barh")
plt.title("Average Price by Location")
plt.xlabel("Price (Lakhs)")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/avg_price_by_location.png")
plt.close()
print(f"Saved location price plot -> {PLOTS_DIR}/avg_price_by_location.png")

# ---------------------------------------------------------------------------
# 4. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 4: Feature engineering")
print("=" * 60)

# Drop the leaky feature (price_per_sqft is derived FROM price_lakhs, so it
# can't be used as a model input — this is a common beginner mistake to avoid)
model_df = df.drop(columns=["price_per_sqft"])

numeric_features = ["bhk", "total_sqft", "bath", "balcony", "age_years", "near_metro"]
categorical_features = ["location"]

X = model_df[numeric_features + categorical_features]
y = model_df["price_lakhs"]

print(f"Features used: {numeric_features + categorical_features}")
print(f"Target: price_lakhs")

# ---------------------------------------------------------------------------
# 5. TRAIN/TEST SPLIT
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# One-hot encode location, pass numeric features through unchanged
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ],
    remainder="passthrough"
)

# ---------------------------------------------------------------------------
# 6. MODEL 1: LINEAR REGRESSION (baseline)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 5: Training Linear Regression (baseline)")
print("=" * 60)

lr_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", LinearRegression())
])
lr_pipeline.fit(X_train, y_train)
lr_preds = lr_pipeline.predict(X_test)

lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
lr_r2 = r2_score(y_test, lr_preds)
print(f"Linear Regression -> RMSE: {lr_rmse:.2f} lakhs, R2: {lr_r2:.3f}")

# ---------------------------------------------------------------------------
# 7. MODEL 2: RANDOM FOREST (stronger model)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 6: Training Random Forest")
print("=" * 60)

rf_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42))
])
rf_pipeline.fit(X_train, y_train)
rf_preds = rf_pipeline.predict(X_test)

rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
rf_r2 = r2_score(y_test, rf_preds)
print(f"Random Forest -> RMSE: {rf_rmse:.2f} lakhs, R2: {rf_r2:.3f}")

# ---------------------------------------------------------------------------
# 8. COMPARE + SAVE BEST MODEL
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 7: Results summary")
print("=" * 60)

print(f"{'Model':<20}{'RMSE (lakhs)':<15}{'R2':<10}")
print(f"{'Linear Regression':<20}{lr_rmse:<15.2f}{lr_r2:<10.3f}")
print(f"{'Random Forest':<20}{rf_rmse:<15.2f}{rf_r2:<10.3f}")

best_pipeline, best_name = (rf_pipeline, "Random Forest") if rf_rmse < lr_rmse else (lr_pipeline, "Linear Regression")
print(f"\nBest model: {best_name}")

joblib.dump(best_pipeline, MODEL_PATH)
print(f"Saved best model -> {MODEL_PATH}")

print("\nDone. Baseline pipeline complete.")
