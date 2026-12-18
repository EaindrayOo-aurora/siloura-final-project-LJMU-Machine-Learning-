from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Actual body-shape labels
actual = [
    "Hourglass", "Hourglass", "Hourglass", "Hourglass", "Hourglass",
    "Hourglass", "Hourglass", "Hourglass", "Hourglass", "Hourglass",

    "Pear", "Pear", "Pear", "Pear", "Pear",
    "Pear", "Pear", "Pear", "Pear", "Pear",

    "Rectangle", "Rectangle", "Rectangle", "Rectangle", "Rectangle",
    "Rectangle", "Rectangle", "Rectangle", "Rectangle", "Rectangle",

    "Inverted Triangle", "Inverted Triangle", "Inverted Triangle",
    "Inverted Triangle", "Inverted Triangle", "Inverted Triangle",
    "Inverted Triangle", "Inverted Triangle", "Inverted Triangle",
    "Inverted Triangle"
]

# Predicted body-shape labels
predicted = [
    "Hourglass", "Hourglass", "Inverted Triangle", "Hourglass", "Hourglass",
    "Hourglass", "Hourglass", "Hourglass", "Hourglass", "Hourglass",

    "Pear", "Hourglass", "Pear", "Pear", "Pear",
    "Pear", "Pear", "Pear", "Pear", "Pear",

    "Hourglass", "Rectangle", "Rectangle", "Rectangle", "Rectangle",
    "Rectangle", "Rectangle", "Rectangle", "Rectangle", "Rectangle",

    "Inverted Triangle", "Inverted Triangle", "Inverted Triangle",
    "Inverted Triangle", "Inverted Triangle", "Inverted Triangle",
    "Rectangle", "Inverted Triangle", "Inverted Triangle",
    "Inverted Triangle"
]

# Calculate evaluation metrics
accuracy = accuracy_score(actual, predicted)

precision = precision_score(
    actual,
    predicted,
    average="macro"
)

recall = recall_score(
    actual,
    predicted,
    average="macro"
)

f1 = f1_score(
    actual,
    predicted,
    average="macro"
)

print("Unseen Data Evaluation")
print("----------------------")
print(f"Accuracy : {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall   : {recall:.2%}")
print(f"F1-Score : {f1:.2%}")