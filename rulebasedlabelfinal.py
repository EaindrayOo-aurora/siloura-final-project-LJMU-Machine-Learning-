import pandas as pd


print("=" * 60)
print("RULE BASED BODY SHAPE LABELING")
print("=" * 60)


# Load cleaned circumference dataset
df = pd.read_csv("female_cleaned_body_dataset.csv")

print("Rows:", len(df))


def classify_body_shape(row):

    shoulder = row["Shoulder"]
    bust = row["Bust"]
    waist = row["Waist"]
    hip = row["Hip"]


    upper = (shoulder + bust) / 2


    waist_upper = waist / upper
    waist_hip = waist / hip

    upper_vs_hip = (upper - hip) / hip
    hip_vs_upper = (hip - upper) / upper

    bust_hip_difference = abs(bust - hip) / max(bust, hip)


    # Inverted Triangle
    if upper_vs_hip >= 0.05:
        return "Inverted Triangle"


    # Pear
    elif hip_vs_upper >= 0.05:
        return "Pear"


    # Hourglass
    elif (
        bust_hip_difference <= 0.12
        and waist_upper <= 0.82
        and waist_hip <= 0.78
        and abs(shoulder - hip) / hip <= 0.10
    ):
        return "Hourglass"


    # Rectangle
    else:
        return "Rectangle"



df["BodyShape"] = df.apply(
    classify_body_shape,
    axis=1
)



print("\nDistribution:")
print(df["BodyShape"].value_counts())


print("\nPercentage:")
print(
    df["BodyShape"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)



df.to_csv(
    "body_shape_labeled_dataset.csv",
    index=False
)


print("\nSaved body_shape_labeled_dataset.csv")