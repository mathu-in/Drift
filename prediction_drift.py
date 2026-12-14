import numpy as np
from scipy.stats import ks_2samp

np.random.seed(42)

# Historical model predictions
reference_predictions = np.random.normal(5000, 500, 1000)

# Current production predictions
current_predictions = np.random.normal(10000, 1000, 1000)

# Compare prediction distributions
statistic, p_value = ks_2samp(reference_predictions,current_predictions)

print("KS Statistic:", statistic)
print("P-value:", p_value)

if p_value < 0.05:
    print("Prediction Drift Detected")
else:
    print("No statistically significant prediction drift")