import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

import joblib


print("=" * 60)
print("BODY SHAPE MODEL TRAINING")
print("=" * 60)


# ---------------------------------
# Load labeled dataset
# ---------------------------------

df = pd.read_csv("body_shape_labeled_dataset.csv")

print("\nDataset Loaded")
print(df.head())


# ---------------------------------
# Features and Target
# ---------------------------------

X = df[
    [
        "Shoulder",
        "Bust",
        "Waist",
        "Hip",
        "Height"
    ]
]

y = df["BodyShape"]



# ---------------------------------
# Encode labels
# ---------------------------------

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)



# ---------------------------------
# Train Test Split
# ---------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))



# ---------------------------------
# Scaling for KNN
# ---------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)



# ---------------------------------
# Define Models
# ---------------------------------

models = {

    "Decision Tree":
        DecisionTreeClassifier(
            random_state=42
        ),


    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        ),


    "KNN":
        KNeighborsClassifier(
            n_neighbors=5
        )
}



results = {}

best_model = None
best_f1 = 0
best_name = ""



# ---------------------------------
# Train & Evaluate
# ---------------------------------

for name, model in models.items():

    print("\n" + "="*40)
    print(name)
    print("="*40)


    # KNN uses scaled data
    if name == "KNN":

        model.fit(
            X_train_scaled,
            y_train
        )

        y_pred = model.predict(
            X_test_scaled
        )


    else:

        model.fit(
            X_train,
            y_train
        )

        y_pred = model.predict(
            X_test
        )



    accuracy = accuracy_score(
        y_test,
        y_pred
    )


    precision = precision_score(
        y_test,
        y_pred,
        average="weighted"
    )


    recall = recall_score(
        y_test,
        y_pred,
        average="weighted"
    )


    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted"
    )



    results[name] = [
        accuracy,
        precision,
        recall,
        f1
    ]



    print("\nAccuracy:", round(accuracy,4))
    print("Precision:", round(precision,4))
    print("Recall:", round(recall,4))
    print("F1 Score:", round(f1,4))



    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=encoder.classes_
        )
    )



    # ---------------------------------
    # Confusion Matrix
    # ---------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred
    )


    plt.figure(figsize=(6,5))


    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_
    )


    plt.title(
        f"{name} Confusion Matrix"
    )


    plt.xlabel(
        "Predicted"
    )


    plt.ylabel(
        "Actual"
    )


    plt.show()



    # Select best model

    if f1 > best_f1:

        best_f1 = f1
        best_model = model
        best_name = name




# ---------------------------------
# Model Comparison
# ---------------------------------

comparison = pd.DataFrame(
    results,
    index=[
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
).T



print("\nMODEL COMPARISON")

print(comparison)



# ---------------------------------
# Comparison Chart
# ---------------------------------

comparison.plot(
    kind="bar",
    figsize=(10,6)
)


plt.title(
    "Model Performance Comparison"
)


plt.ylabel(
    "Score"
)


plt.xticks(
    rotation=0
)


plt.ylim(
    0,1
)


plt.legend(
    loc="lower right"
)


plt.show()



# ---------------------------------
# Save Best Model
# ---------------------------------

joblib.dump(
    best_model,
    "best_body_shape_model.joblib"
)


joblib.dump(
    encoder,
    "bodyshape_encoder.joblib"
)


joblib.dump(
    scaler,
    "feature_scaler.joblib"
)



print("\nBest Model:", best_name)

print(
    "Best F1 Score:",
    round(best_f1,4)
)


print("\nSaved:")
print("best_body_shape_model.joblib")
print("bodyshape_encoder.joblib")
print("feature_scaler.joblib")