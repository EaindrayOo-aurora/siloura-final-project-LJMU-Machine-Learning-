# Machine Learning-Based Body Shape Classification

## Project Overview

This project focuses on classifying female body shapes using machine learning techniques based on body measurement data. It uses measurements such as shoulder, bust, waist, hip, and height to predict one of four body shape categories.

The project explores data preprocessing, feature engineering, model training, and performance evaluation to identify a suitable classification model.

## Objectives

- Prepare and clean body measurement datasets for machine learning.
- Perform feature engineering using body measurements and measurement ratios.
- Train and compare different classification algorithms.
- Evaluate model performance using test data and cross-validation.
- Test the selected model using unseen data.

## Body Shape Categories

The model classifies body shapes into four categories:

1. Pear
2. Rectangle
3. Hourglass
4. Inverted Triangle

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- XGBoost
- Joblib

## Project Workflow

### 1. Dataset Collection

The project uses body measurement data obtained from the Body Dimension and Measurement Information System (BDIMS) dataset.

The main measurements used include:

- Shoulder
- Bust
- Waist
- Hip
- Height

### 2. Data Preprocessing

The original dataset was prepared before model training. The preprocessing steps included:

- Handling missing values.
- Removing duplicate records.
- Checking invalid and zero or negative measurements.
- Identifying and handling outliers using the Interquartile Range (IQR) method.
- Filtering the dataset to retain female records.

### 3. Feature Engineering

Additional features were created using body measurement ratios to provide more information about body proportions.

These features include:

- Bust-to-Waist Ratio
- Hip-to-Waist Ratio
- Bust-to-Hip Ratio
- Shoulder-to-Hip Ratio
- Waist-to-Height Ratio
- Hip-to-Bust Ratio
- Shoulder-to-Bust Ratio
- Shoulder-to-Waist Ratio
- Hip-to-Height Ratio
- Bust-to-Height Ratio

### 4. Model Training

Three machine learning algorithms were evaluated:

- Decision Tree
- K-Nearest Neighbors (KNN)
- Random Forest

The dataset was divided into training and testing sets using an 80:20 split with stratified sampling. Five-fold Stratified Cross-Validation was also applied.

Random Forest was selected as the final model based on its overall performance.

### 5. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Stratified Cross-Validation

The selected Random Forest model was also tested using unseen data to assess its ability to classify body shapes beyond the training dataset.

## Project Structure

```text
Machinelearning/
│
├── assets/
│
├── .gitignore
├── requirements.txt
│
├── bdims final.csv
├── body_shape_labeled_dataset.csv
├── female_cleaned_body_dataset.csv
│
├── data_cleasning_final.py
├── rulebasedlabelfinal.py
├── fashion_body_ml_project.py
├── modelfinal.py
├── unseentest.py
├── confusionforunseen.py
│
├── feature_importance.csv
└── confusion_matrix_unseen_data.png
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/EaindrayOo-aurora/siloura-final-project-LJMU-Machine-Learning-.git
```

### 2. Navigate to the Project Folder

```bash
cd siloura-final-project-LJMU-Machine-Learning-
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Model Performance

The Random Forest model was selected after comparing its performance with Decision Tree and K-Nearest Neighbors.

The evaluation results are:

| Model | Test Accuracy | Cross-Validation Accuracy |
|---|---:|---:|
| Decision Tree | 93.88% | 90.77% |
| K-Nearest Neighbors | 71.43% | 70.77% |
| Random Forest | 93.88% | 92.82% |

### Unseen Data Evaluation

The selected model was further evaluated using 40 unseen test records.

| Metric | Result |
|---|---:|
| Accuracy | 90.00% |
| Precision | 90.45% |
| Recall | 90.00% |
| F1-score | 90.11% |

These results indicate that the Random Forest model achieved good classification performance on the unseen test data.

## Future Improvements

- Increase the size and diversity of the body measurement dataset.
- Explore additional machine learning and deep learning algorithms.
- Improve classification performance with more representative data.
- Integrate the trained model into a complete web-based fashion recommendation system.

## Author

**Eaindray Oo**

Machine Learning Project – Body Shape Classification
