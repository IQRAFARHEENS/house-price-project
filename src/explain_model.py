import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

# Load trained pipeline
pipeline = joblib.load('models/house_price_model.pkl')

# Extract the trained model from pipeline
model = pipeline.named_steps['model']

# Feature names after preprocessing
feature_names = pipeline.named_steps['preprocess'].get_feature_names_out()

# Coefficients from Linear Regression
coefficients = model.coef_

# Create dataframe
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': coefficients
})

# Sort by absolute importance
importance_df['abs_importance'] = importance_df['importance'].abs()
importance_df = importance_df.sort_values('abs_importance', ascending=False)

# Create output folder
os.makedirs('notebooks/plots', exist_ok=True)

# Plot top 15 important features
plt.figure(figsize=(10,6))
plt.barh(importance_df['feature'][:15], importance_df['importance'][:15])
plt.xlabel('Coefficient Value')
plt.ylabel('Feature')
plt.title('Feature Importance - Bangalore House Price Prediction')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('notebooks/plots/shap_summary.png')
plt.close()

# Save importance table
importance_df.to_csv('notebooks/plots/feature_importance.csv', index=False)

print('Explainability plots generated successfully!')
print('Saved: notebooks/plots/shap_summary.png')
print('Saved: notebooks/plots/feature_importance.csv')