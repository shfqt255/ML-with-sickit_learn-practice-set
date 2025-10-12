from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Sample data
actual = [3, -0.5, 2, 7, 5]
predicted = [2.5, 0.0, 2, 8, 4.5]

# Calculate metrics
mae = mean_absolute_error(actual, predicted)
mse = mean_squared_error(actual, predicted)
rmse = np.sqrt(mse)

# Display results
print("=== Regression Metrics ===")
print(f"Actual values:    {actual}")
print(f"Predicted values: {predicted}")
print("\nResults:")
print(f"MAE  (Mean Absolute Error): {mae:.4f}")
print(f"MSE  (Mean Squared Error):  {mse:.4f}")
print(f"RMSE (Root Mean Squared Error): {rmse:.4f}")