from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

Actual_Value=[0,0,1,1,1,0]
predicted_value=[0,0,1,0,1,1]

print(f"Accurracy: { accuracy_score(Actual_Value, predicted_value)}")
print(f"precision: { precision_score(Actual_Value, predicted_value)}")
print(f"recall: { recall_score(Actual_Value, predicted_value)}")
print(f"f1_score: { f1_score(Actual_Value, predicted_value)}")
