import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Dataset
df = pd.DataFrame([
    ["Swift", 2018, 45000, "Good", 4.5],
    ["Swift", 2020, 25000, "Excellent", 5.5],
    ["Swift", 2016, 70000, "Average", 3.2],
    ["Venue", 2021, 30000, "Excellent", 8.5],
    ["Venue", 2019, 50000, "Good", 7.0],
    ["Venue", 2018, 80000, "Average", 5.5],
    ["Verna", 2022, 20000, "Excellent", 11.0],
    ["Verna", 2019, 45000, "Good", 8.0],
    ["Verna", 2017, 75000, "Average", 6.0],
    ["Baleno", 2021, 35000, "Good", 6.5],
    ["Baleno", 2019, 60000, "Average", 4.8],
    ["i20", 2022, 15000, "Excellent", 9.0],
    ["i20", 2019, 55000, "Good", 6.5],
    ["WagonR", 2017, 80000, "Average", 3.0],
    ["WagonR", 2020, 30000, "Good", 4.8]
], columns=["Car_Name", "Year", "KM_Driven", "Condition", "Price"])

# Only use Year and KM_Driven
X = df[["Year", "KM_Driven"]]
y = df["Price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

best_model = None
best_score = -999
best_name = ""

print("\nMODEL COMPARISON")
print("-" * 50)

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print(f"R² Score : {r2:.4f}")
    print(f"MAE      : {mae:.4f}")

    if r2 > best_score:
        best_score = r2
        best_model = model
        best_name = name

print("\n" + "=" * 50)
print(f"BEST MODEL: {best_name}")
print(f"BEST R² SCORE: {best_score:.4f}")
print("=" * 50)

# Train best model on full dataset
best_model.fit(X, y)

# Save best model
joblib.dump(best_model, "car_model.pkl")

print(f"\n{best_name} saved as car_model.pkl")

# Sample prediction
sample = pd.DataFrame({
    "Year": [2020],
    "KM_Driven": [35000]
})

predicted_price = best_model.predict(sample)

print(f"\nPredicted Price for 2020 model with 35,000 KM:")
print(f"₹ {predicted_price[0]:.2f} Lakhs")