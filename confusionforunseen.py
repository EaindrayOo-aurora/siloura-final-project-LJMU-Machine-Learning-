from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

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

# Order of body-shape categories
labels = [
    "Hourglass",
    "Pear",
    "Rectangle",
    "Inverted Triangle"
]

# Create confusion matrix
cm = confusion_matrix(actual, predicted, labels=labels)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot()

plt.title("Confusion Matrix - Unseen Data")
plt.xlabel("Predicted Body Shape")
plt.ylabel("Actual Body Shape")
plt.tight_layout()

# Save the figure
plt.savefig("confusion_matrix_unseen_data.png", dpi=300, bbox_inches="tight")

plt.show()

# Print the matrix in the console
print("Confusion Matrix:")
print(cm)