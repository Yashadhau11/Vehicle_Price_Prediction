# STEP 1: IMPORT LIBRARIES
import pandas as pd

# STEP 2: LOAD THE DATASET
print("Loading dataset...")
df = pd.read_csv("dataset.csv")
print("Dataset loaded successfully!")

print("\nFirst 5 rows of the data:")
print(df.head())

print("\nDataset info:")
print(df.info())

print("\nMissing values:")
print(df.isna().sum())

# STEP 3: BASIC CLEANING

# Drop rows where price is missing (target value must exist)
df = df.dropna(subset=["price"])

# Remove heavy text columns that are not useful for model training
df = df.drop(columns=["name", "description"], errors="ignore")

print("\nAfter cleaning:")
print(df.info())
print("\nMissing values after cleaning:")
print(df.isna().sum())

# STEP 4: SELECT FEATURES (X) AND TARGET (y)

target = "price"

numeric_features = ["year", "cylinders", "mileage", "doors"]
categorical_features = [
    "make", "model", "engine", "fuel",
    "transmission", "trim", "body",
    "exterior_color", "interior_color", "drivetrain"
]

# Keep only the columns that exist
numeric_features = [col for col in numeric_features if col in df.columns]
categorical_features = [col for col in categorical_features if col in df.columns]

X = df[numeric_features + categorical_features]
y = df[target]

print("\nSelected numeric features:", numeric_features)
print("Selected categorical features:", categorical_features)
print("X shape:", X.shape)
print("y shape:", y.shape)

# STEP 5: TRAIN TEST SPLIT
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTrain size:", X_train.shape)
print("Test size:", X_test.shape)

# STEP 6: PREPROCESSING PIPELINE
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# STEP 7: MODEL DEFINITION
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# STEP 8: FINAL PIPELINE (PREPROCESSOR + MODEL)
clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# STEP 9: TRAIN THE MODEL
print("\nTraining the model...")
clf.fit(X_train, y_train)
print("Model training completed!")

# STEP 10: EVALUATE THE MODEL
from sklearn.metrics import mean_absolute_error, r2_score

print("\nEvaluating the model...")
y_pred = clf.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMean Absolute Error (MAE): {mae:.2f}")
print(f"R² Score: {r2:.3f}")


print("\n--- Vehicle Price Prediction Using User Input ---")

def get_user_input():
    data = {}

    # Numeric inputs
    data["year"] = int(input("Enter vehicle manufacturing year (e.g., 2020): "))
    data["cylinders"] = int(input("Enter number of cylinders (e.g., 4, 6, 8): "))
    data["mileage"] = float(input("Enter mileage (e.g., 20000): "))
    data["doors"] = int(input("Enter number of doors (e.g., 4): "))

    # Categorical inputs
    data["make"] = input("Enter make (e.g., Toyota, Ford): ")
    data["model"] = input("Enter model (e.g., Camry, F-150): ")
    data["engine"] = input("Enter engine type (e.g., 2.0L I4): ")
    data["fuel"] = input("Enter fuel type (Gasoline/Diesel/Electric): ")
    data["transmission"] = input("Enter transmission (Automatic/Manual): ")
    data["trim"] = input("Enter trim (e.g., XLE, Sport, Base): ")
    data["body"] = input("Enter body type (SUV/Sedan/Pickup Truck): ")
    data["exterior_color"] = input("Enter exterior color: ")
    data["interior_color"] = input("Enter interior color: ")
    data["drivetrain"] = input("Enter drivetrain (FWD/RWD/AWD/4WD): ")

    # Convert to DataFrame so model can read it
    return pd.DataFrame([data])

# Get input from user
user_df = get_user_input()

# Predict using trained model
predicted_value = clf.predict(user_df)[0]

print(f"\nPredicted Vehicle Price: ${predicted_value:,.2f}")
print("\nThank you for using the Vehicle Price Predictor!")


