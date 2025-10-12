from sklearn.metrics import confusion_matrix
import numpy as np

# Realistic binary classification example
actual = [0, 1, 1, 0, 1, 0, 1, 1, 0, 0]  # Actual labels (0 or 1)
pred =   [1, 1, 1, 0, 0, 0, 1, 0, 0, 1]  # Predicted labels (0 or 1)

cm = confusion_matrix(actual, pred)
print("Confusion Matrix:")
print(cm)

# To understand what the matrix means:
print("\nInterpretation:")
print("[[TN, FP]")  
print(" [FN, TP]]")
print(f"True Negatives: {cm[0,0]}")
print(f"False Positives: {cm[0,1]}")
print(f"False Negatives: {cm[1,0]}")
print(f"True Positives: {cm[1,1]}")