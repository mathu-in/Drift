import pandas as pd
import numpy as np

from evidently import Report
from evidently.presets import DataDriftPreset

# Reference data: historical telecom data
np.random.seed(42)

reference_data = pd.DataFrame({
    "active_calls": np.random.normal(5000, 500, 1000),
    "cpu_usage": np.random.normal(45, 5, 1000),
    "memory_usage": np.random.normal(60, 5, 1000),
    "latency": np.random.normal(100, 10, 1000)
})

# Current data: production telecom data
production_data = pd.DataFrame({
    "active_calls": np.random.normal(10000, 1000, 1000),
    "cpu_usage": np.random.normal(80, 5, 1000),
    "memory_usage": np.random.normal(85, 5, 1000),
    "latency": np.random.normal(180, 20, 1000)
})

# Generate drift report
report = Report([
    DataDriftPreset(method="psi")
])

snapshot = report.run(
    production_data,
    reference_data
)

# Save visual report
snapshot.save_html("data_drift_report.html")

print("Data drift report generated!")