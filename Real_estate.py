import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Task 1 Create a synthetic dataset & Build Model
np.random.seed(42)
n_records = 60
data = {
    'area_sqft': np.random.randint(500, 4000, n_records), 
    'num_bedrooms': np.random.randint(1, 6, n_records),
    'age_years': np.random.randint(0, 40, n_records)
}
df = pd.DataFrame(data)
df['price_lakhs'] = (df['area_sqft'] * 0.5) + (df['num_bedrooms'] * 15) - (df['age_years'] * 2) + np.random.normal(0, 20, n_records)
X = df[['area_sqft', 'num_bedrooms', 'age_years']]
y = df['price_lakhs']

# Splitting into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Building Multiple Linear Regression Model using scikit-learn
model = LinearRegression()
model.fit(X_train, y_train)
print(f"\nIntercept: {model.intercept_:.2f}")
for feature, coef in zip(X.columns, model.coef_):
    print(f"\nCoefficient for {feature}: {coef:.2f}")
 
 # First five actual Vs. predicted Values
    y_pred = model.predict(X_test)
    comparison = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
    print("\nFirst five Actual vs Predicted values:") 
    print(comparison.head())

# Task 2 Evaluate your model using MAE, RMSE, and R².
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"\nMAE: {mae:.2f}")
print(f"\nRMSE: {rmse:.2f}")
print(f"\nR2 Score: {r2:.2f}")

# Explanation of each metrics
"""
"MAE tells us the average amount our price guesses are off by in Lakhs. 
RMSE is similar, but it grows much larger if we make a few really big mistakes. 
The R^2 score is like a grade for our model; a score of 1.0 means our features 
                    (like area and bedrooms) explain the house price perfectly."
"""

# Task 3 Compute the residuals for all predictions.
residuals = y_test - y_pred

# Ploting Histogram using Matplotlib
plt.figure(figsize=(10, 6))
plt.hist(residuals, bins=15, color='royalblue', edgecolor='black')
plt.title('Distribution of Residuals')
plt.xlabel('Residual (Actual - Predicated)')
plt.ylabel('Frequency')
plt.axvline(0, color='red', linestyle='--')
plt.show()

"""
Task 3 Explanation:
A residual represents the error for a specific observation (the distance from the data point to the regression line).
A bell-shaped (normal) distribution of residuals suggests that the model is well-fitted and the errors are random.
"""