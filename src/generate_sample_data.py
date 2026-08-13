"""
Generates a synthetic-but-realistic Bangalore housing dataset so you can
build and test the full pipeline before plugging in real scraped/Kaggle data.

Columns mimic what you'll find in real listings (and the popular Kaggle
"Bengaluru House Price Data" dataset), so swapping in real data later is easy.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N = 3000

locations = [
    "Whitefield", "Electronic City", "Koramangala", "Indiranagar",
    "HSR Layout", "Marathahalli", "Yelahanka", "JP Nagar",
    "Hebbal", "Bannerghatta Road", "Sarjapur Road", "BTM Layout"
]

# Rough relative desirability multiplier per location (drives price differences)
location_premium = {
    "Whitefield": 1.05, "Electronic City": 0.85, "Koramangala": 1.35,
    "Indiranagar": 1.30, "HSR Layout": 1.20, "Marathahalli": 1.0,
    "Yelahanka": 0.80, "JP Nagar": 1.05, "Hebbal": 1.10,
    "Bannerghatta Road": 0.90, "Sarjapur Road": 0.95, "BTM Layout": 1.05
}

bhk = np.random.choice([1, 2, 3, 4, 5], size=N, p=[0.1, 0.35, 0.35, 0.15, 0.05])
sqft = (bhk * 450 + np.random.normal(200, 150, N)).clip(300, 6000)
bath = (bhk + np.random.choice([0, 1], size=N, p=[0.7, 0.3])).clip(1, 6)
balcony = np.random.choice([0, 1, 2, 3], size=N, p=[0.15, 0.35, 0.35, 0.15])
age_years = np.random.randint(0, 25, size=N)
location_choice = np.random.choice(locations, size=N)
near_metro = np.random.choice([0, 1], size=N, p=[0.6, 0.4])

# Base price per sqft in lakhs (rough Bangalore ballpark), then adjust
base_price_per_sqft = 6500  # INR
premium = np.array([location_premium[loc] for loc in location_choice])
metro_bonus = 1 + (near_metro * 0.08)
age_penalty = 1 - (age_years * 0.006)

price_per_sqft = base_price_per_sqft * premium * metro_bonus * age_penalty
price_inr = price_per_sqft * sqft
noise = np.random.normal(1, 0.07, N)  # market noise
price_inr = price_inr * noise

price_lakhs = (price_inr / 100000).round(2)

df = pd.DataFrame({
    "location": location_choice,
    "bhk": bhk,
    "total_sqft": sqft.round(0).astype(int),
    "bath": bath,
    "balcony": balcony,
    "age_years": age_years,
    "near_metro": near_metro,
    "price_lakhs": price_lakhs
})

# Inject some realistic messiness (missing values, so cleaning has something to do)
for col in ["bath", "balcony", "age_years"]:
    mask = np.random.rand(N) < 0.03
    df.loc[mask, col] = np.nan

os.makedirs("data", exist_ok=True)
out_path = "data/raw_bangalore_housing.csv"
df.to_csv(out_path, index=False)
print(f"Generated {N} rows -> {out_path}")
print(df.head())
