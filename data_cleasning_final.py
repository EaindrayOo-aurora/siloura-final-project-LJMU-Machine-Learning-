import pandas as pd

print("=" * 70)
print("WOMEN BODY MEASUREMENT DATA CLEANING")
print("=" * 70)


# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

df = pd.read_csv("bdims final.csv")


print("\nDataset Loaded Successfully!")

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])


# --------------------------------------------------
# Check Columns
# --------------------------------------------------

print("\nDataset Columns:")
print(df.columns.tolist())


# --------------------------------------------------
# Check Gender Distribution
# --------------------------------------------------

print("\nGender Distribution:")

print(df["sex"].value_counts())


# --------------------------------------------------
# Keep Women Only
# sex = 0 --> Women
# --------------------------------------------------

df = df[df["sex"] == 0]


print("\nAfter Female Filtering")

print("Women Samples:", len(df))


# --------------------------------------------------
# Missing Values
# --------------------------------------------------

print("\nMissing Values:")

print(df.isnull().sum())


df = df.dropna()


# --------------------------------------------------
# Duplicate Removal
# --------------------------------------------------

duplicates = df.duplicated().sum()

print("\nDuplicate Rows:", duplicates)


df = df.drop_duplicates()


# --------------------------------------------------
# Select Required Measurements
# --------------------------------------------------

df = df[

    [
        "sho_gi",
        "che_gi",
        "wai_gi",
        "hip_gi",
        "hgt"
    ]

]


# --------------------------------------------------
# Rename Columns
# --------------------------------------------------

df.rename(

    columns={

        "sho_gi": "Shoulder",

        "che_gi": "Bust",

        "wai_gi": "Waist",

        "hip_gi": "Hip",

        "hgt": "Height"

    },

    inplace=True

)


print("\nSelected Features:")

print(df.head())


# --------------------------------------------------
# Remove Invalid Measurements
# --------------------------------------------------

print("\nRemoving Invalid Measurements...")


df = df[

    (df["Shoulder"] > 0) &
    (df["Bust"] > 0) &
    (df["Waist"] > 0) &
    (df["Hip"] > 0) &
    (df["Height"] > 0)

]


# --------------------------------------------------
# Outlier Detection Using IQR
# --------------------------------------------------

print("\nDetecting Outliers...")


Q1 = df.quantile(0.25)

Q3 = df.quantile(0.75)

IQR = Q3 - Q1


before = len(df)


df = df[

    ~(

        (df < (Q1 - 1.5 * IQR)) |

        (df > (Q3 + 1.5 * IQR))

    ).any(axis=1)

]


after = len(df)


print("\nRows Before Outlier Removal :", before)

print("Rows After Outlier Removal  :", after)

print("Outliers Removed            :", before - after)



# --------------------------------------------------
# Final Dataset Information
# --------------------------------------------------

print("\nFinal Clean Dataset")

print(df.head())


print("\nShape:")

print(df.shape)


print("\nStatistics:")

print(df.describe())


# --------------------------------------------------
# Save Clean Dataset
# --------------------------------------------------

df.to_csv(

    "female_cleaned_body_dataset.csv",

    index=False

)


print("\nSaved Successfully!")

print("✓ female_cleaned_body_dataset.csv")


print("\nCleaning Completed!")