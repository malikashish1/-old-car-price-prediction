import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# =====================================================
# DATASET
# =====================================================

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

# =====================================================
# FEATURES AND TARGET
# =====================================================

X = df.drop("Price", axis=1)
y = df["Price"]

# =====================================================
# PREPROCESSING
# =====================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            ["Car_Name", "Condition"]
        )
    ],
    remainder="passthrough"
)

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# MODEL 1 : LINEAR REGRESSION
# =====================================================

lr_model = make_pipeline(
    preprocessor,
    LinearRegression()
)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_mae = mean_absolute_error(y_test, lr_pred)
lr_r2 = r2_score(y_test, lr_pred)

lr_cv_r2 = cross_val_score(
    lr_model,
    X,
    y,
    cv=5,
    scoring="r2"
).mean()

# =====================================================
# MODEL 2 : RANDOM FOREST
# =====================================================

rf_model = make_pipeline(
    preprocessor,
    RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_r2 = r2_score(y_test, rf_pred)

rf_cv_r2 = cross_val_score(
    rf_model,
    X,
    y,
    cv=5,
    scoring="r2"
).mean()

# =====================================================
# RESULTS
# =====================================================

print("=" * 50)
print("LINEAR REGRESSION")
print("=" * 50)
print(f"MAE      : {lr_mae:.4f}")
print(f"R² Score : {lr_r2:.4f}")
print(f"CV R²    : {lr_cv_r2:.4f}")

print("\n" + "=" * 50)
print("RANDOM FOREST")
print("=" * 50)
print(f"MAE      : {rf_mae:.4f}")
print(f"R² Score : {rf_r2:.4f}")
print(f"CV R²    : {rf_cv_r2:.4f}")

# =====================================================
# BEST MODEL DECISION
# Priority:
# 1. Higher Cross Validation R²
# 2. Higher Test R²
# 3. Lower MAE
# =====================================================

if rf_cv_r2 > lr_cv_r2:
    best_model = rf_model
    best_name = "Random Forest"
    best_mae = rf_mae
    best_r2 = rf_r2
    best_cv_r2 = rf_cv_r2

elif lr_cv_r2 > rf_cv_r2:
    best_model = lr_model
    best_name = "Linear Regression"
    best_mae = lr_mae
    best_r2 = lr_r2
    best_cv_r2 = lr_cv_r2

else:
    if rf_r2 > lr_r2:
        best_model = rf_model
        best_name = "Random Forest"
        best_mae = rf_mae
        best_r2 = rf_r2
        best_cv_r2 = rf_cv_r2
    elif lr_r2 > rf_r2:
        best_model = lr_model
        best_name = "Linear Regression"
        best_mae = lr_mae
        best_r2 = lr_r2
        best_cv_r2 = lr_cv_r2
    else:
        if rf_mae < lr_mae:
            best_model = rf_model
            best_name = "Random Forest"
            best_mae = rf_mae
            best_r2 = rf_r2
            best_cv_r2 = rf_cv_r2
        else:
            best_model = lr_model
            best_name = "Linear Regression"
            best_mae = lr_mae
            best_r2 = lr_r2
            best_cv_r2 = lr_cv_r2

# =====================================================
# TRAIN BEST MODEL ON COMPLETE DATA
# =====================================================

best_model.fit(X, y)

# =====================================================
# SAVE MODEL
# =====================================================

joblib.dump(best_model, "car_model.pkl")

print("\n" + "=" * 50)
print("BEST MODEL SELECTED")
print("=" * 50)

print(f"Model    : {best_name}")
print(f"MAE      : {best_mae:.4f}")
print(f"R² Score : {best_r2:.4f}")
print(f"CV R²    : {best_cv_r2:.4f}")

print("\nModel saved successfully as 'car_model.pkl'")

# =====================================================
# SAMPLE PREDICTION
# =====================================================

new_car = pd.DataFrame([[
    "Swift",
    2021,
    28000,
    "Good"
]], columns=[
    "Car_Name",
    "Year",
    "KM_Driven",
    "Condition"
])

predicted_price = best_model.predict(new_car)

print(
    f"\nPredicted Price: ₹ {predicted_price[0]:.2f} Lakhs"
)
