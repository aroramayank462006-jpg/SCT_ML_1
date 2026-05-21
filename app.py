# ============================================================
#  House Price Prediction - Linear Regression
#  SkillCraft Technology Internship | Task 01
#  Author: [Mayank]
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────
# Option A: Load from CSV (House Price Dataset)
# df = pd.read_csv('house_prices.csv')

# Option B: Synthetic dataset (use if CSV not available)
np.random.seed(42)
n = 1000

sqft        = np.random.randint(500, 5000, n)
bedrooms    = np.random.randint(1, 6, n)
bathrooms   = np.random.randint(1, 5, n)
age         = np.random.randint(0, 50, n)
garage      = np.random.randint(0, 3, n)

# Realistic price formula + noise
price = (
    150 * sqft
    + 8000  * bedrooms
    + 12000 * bathrooms
    - 500   * age
    + 6000  * garage
    + np.random.normal(0, 15000, n)
)
price = np.maximum(price, 50000)   # no negative prices

df = pd.DataFrame({
    'sqft'      : sqft,
    'bedrooms'  : bedrooms,
    'bathrooms' : bathrooms,
    'age'       : age,
    'garage'    : garage,
    'price'     : price
})

print("=" * 55)
print("  HOUSE PRICE PREDICTION — LINEAR REGRESSION")
print("=" * 55)
print(f"\n📊 Dataset Shape : {df.shape}")
print(f"\n{df.describe().round(2)}")

# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
print("\n🔍 Missing Values:\n", df.isnull().sum())
print("\n📈 Correlation with Price:\n",
      df.corr()['price'].sort_values(ascending=False).round(3))

# Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, square=True)
plt.title("Feature Correlation Heatmap", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("heatmap.png", dpi=150)
plt.show()

# Price Distribution
plt.figure(figsize=(8, 4))
sns.histplot(df['price'], bins=40, kde=True, color='steelblue')
plt.title("House Price Distribution", fontsize=13, fontweight='bold')
plt.xlabel("Price ($)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("price_distribution.png", dpi=150)
plt.show()

# Scatter: sqft vs price
plt.figure(figsize=(7, 5))
plt.scatter(df['sqft'], df['price'], alpha=0.4, color='teal', edgecolors='none')
plt.title("Square Footage vs Price", fontsize=13, fontweight='bold')
plt.xlabel("Square Footage")
plt.ylabel("Price ($)")
plt.tight_layout()
plt.savefig("sqft_vs_price.png", dpi=150)
plt.show()

# ─────────────────────────────────────────────
# 3. FEATURE SELECTION & TRAIN/TEST SPLIT
# ─────────────────────────────────────────────
features = ['sqft', 'bedrooms', 'bathrooms', 'age', 'garage']
X = df[features]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n✂️  Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ─────────────────────────────────────────────
# 4. FEATURE SCALING
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 5. TRAIN LINEAR REGRESSION MODEL
# ─────────────────────────────────────────────
model = LinearRegression()
model.fit(X_train_sc, y_train)

print("\n🧮 Model Coefficients:")
for feat, coef in zip(features, model.coef_):
    print(f"   {feat:>12s}  →  {coef:>10.2f}")
print(f"   {'Intercept':>12s}  →  {model.intercept_:>10.2f}")

# ─────────────────────────────────────────────
# 6. PREDICTIONS & EVALUATION
# ─────────────────────────────────────────────
y_pred = model.predict(X_test_sc)

mae   = mean_absolute_error(y_test, y_pred)
mse   = mean_squared_error(y_test, y_pred)
rmse  = np.sqrt(mse)
r2    = r2_score(y_test, y_pred)

print("\n📊 Model Performance:")
print(f"   MAE  : ${mae:,.2f}")
print(f"   RMSE : ${rmse:,.2f}")
print(f"   R²   : {r2:.4f}  ({r2*100:.2f}% variance explained)")

# ─────────────────────────────────────────────
# 7. VISUALISE RESULTS
# ─────────────────────────────────────────────

# Actual vs Predicted
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, alpha=0.4, color='royalblue', edgecolors='none')
mn, mx = y_test.min(), y_test.max()
plt.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect Fit')
plt.title("Actual vs Predicted Prices", fontsize=13, fontweight='bold')
plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.show()

# Residuals
residuals = y_test - y_pred
plt.figure(figsize=(8, 4))
plt.hist(residuals, bins=40, color='salmon', edgecolor='white')
plt.axvline(0, color='black', linestyle='--')
plt.title("Residuals Distribution", fontsize=13, fontweight='bold')
plt.xlabel("Residual ($)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("residuals.png", dpi=150)
plt.show()

# Feature Importance (by absolute coefficient)
plt.figure(figsize=(7, 4))
coef_df = pd.DataFrame({'Feature': features,
                        'Coefficient': np.abs(model.coef_)}).sort_values(
                        'Coefficient', ascending=True)
plt.barh(coef_df['Feature'], coef_df['Coefficient'], color='mediumseagreen')
plt.title("Feature Importance (Abs. Coefficients)", fontsize=13, fontweight='bold')
plt.xlabel("|Coefficient|")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()

# ─────────────────────────────────────────────
# 8. SINGLE PREDICTION DEMO
# ─────────────────────────────────────────────
print("\n🏠 Sample Prediction:")
sample = pd.DataFrame([{
    'sqft': 2000, 'bedrooms': 3, 'bathrooms': 2, 'age': 10, 'garage': 1
}])
sample_sc = scaler.transform(sample)
predicted_price = model.predict(sample_sc)[0]
print(f"   Input  : 2000 sqft | 3 bed | 2 bath | 10 yrs old | 1 garage")
print(f"   Output : Predicted Price = ${predicted_price:,.0f}")

print("\n✅ All charts saved. Project complete!")
