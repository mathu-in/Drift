import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

np.random.seed(42)

# Historical training data
X_train = np.random.normal(5000, 500, (1000, 1))

# Old relationship
y_train = 1.2 * X_train.ravel() + np.random.normal(0, 100, 1000)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Test on old traffic pattern
X_test = np.random.normal(5000, 500, (200, 1))
y_test = 1.2 * X_test.ravel() + np.random.normal(0, 100, 200)

old_predictions = model.predict(X_test)

old_mae = mean_absolute_error(y_test, old_predictions)

# New relationship after software upgrade
y_production = (1.8 * X_test.ravel() + np.random.normal(0, 100, 200))

new_predictions = model.predict(X_test)

new_mae = mean_absolute_error(y_production, new_predictions)

print("Old MAE:", round(old_mae, 2))
print("Production MAE:", round(new_mae, 2))

if new_mae > old_mae * 2:
    print("Possible Concept Drift Detected")