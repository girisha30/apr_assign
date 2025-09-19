# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- 1. Load the Dataset ---
try:
    df = pd.read_csv('insurance.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'insurance.csv' not found. Please ensure the file is in the correct directory.")
    exit()

# --- 2. Prepare the Data ---
# Define features (X) and the target (y)
X = df.drop('charges', axis=1)
y = df['charges']

# Identify categorical and numerical feature names
categorical_features = X.select_dtypes(include=['object']).columns
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns

# Create a preprocessing pipeline to handle different data types
# Categorical features will be one-hot encoded.
# Numerical features will be scaled.
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', drop='first'), categorical_features)
    ])

# --- 3. Split Data into Training and Testing Sets ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 4. Train and Evaluate the Linear Regression Model ---
print("\n--- Training Linear Regression Model ---")
# Create a pipeline that first preprocesses the data, then fits the model
lr_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('regressor', LinearRegression())])

# Train the model
lr_pipeline.fit(X_train, y_train)

# Make predictions on the test set
y_pred_lr = lr_pipeline.predict(X_test)

# Evaluate the model
print("\n--- Linear Regression Evaluation Results ---")
print(f"R-squared (R2): {r2_score(y_test, y_pred_lr):.4f}")
print(f"Mean Absolute Error (MAE): ${mean_absolute_error(y_test, y_pred_lr):,.2f}")
print(f"Mean Squared Error (MSE): ${mean_squared_error(y_test, y_pred_lr):,.2f}")


# --- 5. Train and Evaluate the K-Nearest Neighbors (KNN) Model ---
print("\n--- Training K-Nearest Neighbors (KNN) Model ---")
# Create the KNN pipeline
# n_neighbors=7 is a common starting point, you can experiment with this value
knn_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('regressor', KNeighborsRegressor(n_neighbors=7))])

# Train the model
knn_pipeline.fit(X_train, y_train)

# Make predictions on the test set
y_pred_knn = knn_pipeline.predict(X_test)

# Evaluate the model
print("\n--- K-Nearest Neighbors (KNN) Evaluation Results ---")
print(f"R-squared (R2): {r2_score(y_test, y_pred_knn):.4f}")
print(f"Mean Absolute Error (MAE): ${mean_absolute_error(y_test, y_pred_knn):,.2f}")
print(f"Mean Squared Error (MSE): ${mean_squared_error(y_test, y_pred_knn):,.2f}")