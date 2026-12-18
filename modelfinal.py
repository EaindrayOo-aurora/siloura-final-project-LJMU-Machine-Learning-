import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


print("=" * 70)
print("BODY SHAPE CLASSIFICATION MODEL")
print("=" * 70)


# ==================================================
# 1. Load Dataset
# ==================================================

df = pd.read_csv(
    "body_shape_labeled_dataset.csv"
)


print("\nDataset Loaded")
print("Rows:", len(df))


print("\nBody Shape Distribution")
print(df["BodyShape"].value_counts())



# ==================================================
# 2. Feature Engineering
# ==================================================

eps = 1e-6


df["Bust_Waist"] = df["Bust"] / (df["Waist"] + eps)

df["Hip_Waist"] = df["Hip"] / (df["Waist"] + eps)

df["Bust_Hip"] = df["Bust"] / (df["Hip"] + eps)

df["Shoulder_Hip"] = df["Shoulder"] / (df["Hip"] + eps)

df["Waist_Height"] = df["Waist"] / (df["Height"] + eps)

df["Hip_Bust"] = df["Hip"] / (df["Bust"] + eps)

df["Shoulder_Bust"] = df["Shoulder"] / (df["Bust"] + eps)

df["Shoulder_Waist"] = df["Shoulder"] / (df["Waist"] + eps)

df["Hip_Height"] = df["Hip"] / (df["Height"] + eps)

df["Bust_Height"] = df["Bust"] / (df["Height"] + eps)



# ==================================================
# 3. Features
# ==================================================

feature_cols = [

    "Shoulder",
    "Bust",
    "Waist",
    "Hip",
    "Height",

    "Bust_Waist",
    "Hip_Waist",
    "Bust_Hip",

    "Shoulder_Hip",
    "Waist_Height",

    "Hip_Bust",
    "Shoulder_Bust",
    "Shoulder_Waist",

    "Hip_Height",
    "Bust_Height"

]


X = df[feature_cols]

y = df["BodyShape"]



# ==================================================
# 4. Encode Labels
# ==================================================

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)


print("\nClasses:")
print(list(encoder.classes_))



# ==================================================
# 5. Split Dataset
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y_encoded,

    test_size=0.2,

    random_state=42,

    stratify=y_encoded

)


print("\nTraining:", len(X_train))
print("Testing :", len(X_test))



# ==================================================
# 6. Define Models
# ==================================================


models = {



"Decision Tree":

DecisionTreeClassifier(

    random_state=42,

    max_depth=8,

    min_samples_split=3,

    min_samples_leaf=1,

    class_weight="balanced"

),



"KNN":

Pipeline([

    ("scaler", StandardScaler()),

    ("knn",

     KNeighborsClassifier(

        n_neighbors=5,

        weights="distance"

     ))

]),



"Random Forest":

RandomForestClassifier(

    n_estimators=500,

    max_depth=None,

    min_samples_split=2,

    min_samples_leaf=1,

    max_features="sqrt",

    random_state=42

)

}



# ==================================================
# 7. Train + Evaluate
# ==================================================

results = {}

best_model = None
best_name = ""
best_score = 0


cv = StratifiedKFold(

    n_splits=5,

    shuffle=True,

    random_state=42

)



for name, model in models.items():


    print("\n")
    print("="*60)
    print(name)
    print("="*60)


    model.fit(

        X_train,

        y_train

    )


    prediction = model.predict(

        X_test

    )



    accuracy = accuracy_score(

        y_test,

        prediction

    )


    precision = precision_score(

        y_test,

        prediction,

        average="weighted",

        zero_division=0

    )


    recall = recall_score(

        y_test,

        prediction,

        average="weighted",

        zero_division=0

    )


    f1 = f1_score(

        y_test,

        prediction,

        average="weighted",

        zero_division=0

    )



    cv_score = cross_val_score(

        model,

        X_train,

        y_train,

        cv=cv,

        scoring="accuracy"

    )



    print("Accuracy :", round(accuracy,4))
    print("Precision:", round(precision,4))
    print("Recall   :", round(recall,4))
    print("F1 Score :", round(f1,4))
    print("CV Mean  :", round(cv_score.mean(),4))



    print("\nClassification Report")

    print(

        classification_report(

            y_test,

            prediction,

            target_names=encoder.classes_,

            zero_division=0

        )

    )



    # Confusion Matrix
    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        prediction,
        labels=range(len(encoder.classes_))
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_,
        linewidths=0.5,
        linecolor="black",
        annot_kws={"size": 12},
        cbar=True
    )

    plt.title(
        f"{name} Confusion Matrix",
        fontsize=15,
        pad=15
    )

    plt.xlabel(
        "Predicted Body Shape",
        fontsize=12,
        labelpad=10
    )

    plt.ylabel(
        "Actual Body Shape",
        fontsize=12,
        labelpad=10
    )

    plt.xticks(
        rotation=30,
        ha="right",
        fontsize=10
    )

    plt.yticks(
        rotation=0,
        fontsize=10
    )

    plt.tight_layout()
    plt.show()



    results[name] = [

        accuracy,

        precision,

        recall,

        f1,

        cv_score.mean()

    ]



    score = (

        accuracy +

        cv_score.mean()

    ) / 2



    if score > best_score:

        best_score = score

        best_model = model

        best_name = name




# ==================================================
# 8. Comparison Table
# ==================================================

comparison = pd.DataFrame(

    results,

    index=[

        "Accuracy",

        "Precision",

        "Recall",

        "F1 Score",

        "CV Accuracy"

    ]

).T



print("\n")
print("="*70)
print("MODEL COMPARISON")
print("="*70)


print(comparison)



comparison.to_csv(

    "model_comparison.csv"

)



comparison.plot(

    kind="bar",

    figsize=(10,5)

)


plt.title(
    "Model Performance Comparison"
)


plt.ylabel(
    "Score"
)


plt.ylim(0,1)


plt.grid(axis="y")


plt.show()



# ==================================================
# 9. Save Best Model
# ==================================================

print("\n")
print("="*70)
print("BEST MODEL")
print("="*70)


print(
    "Selected:",
    best_name
)


print(
    "Score:",
    round(best_score,4)
)



joblib.dump(

    best_model,

    "best_body_shape_model.joblib"

)


joblib.dump(

    encoder,

    "bodyshape_encoder.joblib"

)


joblib.dump(

    feature_cols,

    "feature_columns.joblib"

)


print("\nArtifacts Saved Successfully!")