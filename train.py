
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error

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

# Input and Output
X = df.drop("Price", axis=1)
y = df["Price"]

# Preprocessing + ML Model
preprocessor = ColumnTransformer([
    ("encoder", OneHotEncoder(handle_unknown="ignore"),
     ["Car_Name", "Condition"])
], remainder="passthrough")

model = make_pipeline(
    preprocessor,
    RandomForestRegressor(n_estimators=100, random_state=42)
)

# Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

print("MAE:", mean_absolute_error(y_test, model.predict(X_test)))

# Train on complete data and save
model.fit(X, y)
joblib.dump(model, "car_model.pkl")

print("Model saved successfully!")
