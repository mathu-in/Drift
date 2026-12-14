import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Historical monitoring results
monitoring_data = pd.DataFrame({
    "month": ["Jan", "Feb", "Mar", "Apr"],
    "actual": [5000, 5500, 6000, 8000],
    "predicted": [4950, 5450, 5800, 6800]
})

mae = mean_absolute_error(
    monitoring_data["actual"],
    monitoring_data["predicted"]
)

rmse = np.sqrt(mean_squared_error(
    monitoring_data["actual"],
    monitoring_data["predicted"]
))

print("MAE:", mae)
print("RMSE:", rmse)

# Illustrative business threshold
if mae > 500:
    print("ALERT: Model performance degradation!")
    print("Investigate model drift and retraining.")
else:
    print("Model performance is within threshold.")