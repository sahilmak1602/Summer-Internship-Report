# Summer Internship Report -- Data Science & Machine Learning

This repository contains practical Data Science and Machine Learning
projects completed as part of a summer internship at **Brainybeam
Info-Tech Pvt. Ltd.**

The repository currently includes three Jupyter notebooks:

-   `Task_16.ipynb` -- Hotel Booking Prediction
-   `Task_17.ipynb` -- Air Pollution Statistical Analysis
-   `Task_18.ipynb` -- Customer Spending Score Prediction

## Projects

### Task 16: Hotel Booking Prediction with AdaBoost and Hyperparameter Optimization

**Goal:** Predict whether a hotel booking will be cancelled using
booking-related information.

**Dataset:** `hotel_bookings.csv`\
**Main tools:** Python, Pandas, NumPy, Scikit-learn, Matplotlib

**Workflow:** 1. Load and explore the hotel booking dataset. 2. Handle
missing values and remove duplicate records. 3. Encode categorical
columns and prepare features. 4. Split the data into training and
testing sets. 5. Scale the features. 6. Train and compare AdaBoost,
Logistic Regression, Random Forest, and SVM models. 7. Tune Random
Forest hyperparameters using `GridSearchCV`. 8. Evaluate the selected
model and inspect feature importance.

**Reported result:** The tuned Random Forest achieved approximately
**85.28% test accuracy** and **0.711 F1-score**. Its five-fold
cross-validation average accuracy was approximately **85.14%**.

### Task 17: Air Pollution Statistical Analysis Using Hypothesis Testing

**Goal:** Study air pollution patterns across seasons and city types in
India, and test whether observed differences are statistically
significant.

**Dataset:** `city_day.csv` (India Air Quality dataset)\
**Main tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy

**Key data fields:** City, Date, PM2.5, PM10, NO, NO2, NOx, NH3, CO,
SO2, O3, Benzene, Toluene, Xylene, AQI, and AQI bucket.

**Workflow:** 1. Load and inspect the air quality dataset. 2. Remove
records missing PM2.5 or AQI and convert dates to datetime. 3. Create
seasonal categories: Winter, Summer, Monsoon, and Post-Monsoon. 4.
Categorize cities as Metropolitan or Rural using the notebook's city
list. 5. Visualize seasonal PM2.5, AQI by city type, and AQI bucket
distributions. 6. Apply statistical tests: - Mann--Whitney U test for
Winter vs Summer PM2.5. - Mann--Whitney U test for Metropolitan vs Rural
AQI. - One-way ANOVA for PM2.5 across seasons. - Chi-square tests for
AQI bucket association with Season and City Type.

**Reported result:** The notebook reports p-values below 0.05 for the
listed hypothesis tests, indicating statistically significant
differences or associations in the comparisons performed.

### Task 18: Customer Spending Score Prediction Using Random Forest Regression

**Goal:** Predict a mall customer's Spending Score (1--100) using
demographic information.

**Dataset:** `Mall_Customers.csv` (the notebook loads
`Mall_Customers (1).csv`)\
**Main tools:** Python, Pandas, NumPy, Scikit-learn, SHAP, Streamlit

**Workflow:** 1. Load and explore the Mall Customers dataset. 2. Remove
the `CustomerID` column and encode Gender. 3. Select Age, Gender, and
Annual Income as input features. 4. Split the dataset into training and
testing sets. 5. Train a Random Forest Regressor. 6. Predict customer
spending scores and evaluate using Mean Squared Error. 7. Use SHAP to
explain feature contributions. 8. The project report also describes a
Streamlit interface for individual and batch predictions.

**Reported result:** The notebook reports a Mean Squared Error (MSE) of
approximately **459.34**.

## Technology Stack

-   **Language:** Python 3
-   **Data handling:** Pandas, NumPy
-   **Machine Learning:** Scikit-learn
-   **Statistics:** SciPy
-   **Visualization:** Matplotlib, Seaborn
-   **Explainable AI:** SHAP
-   **Interactive application:** Streamlit (described in Task 18)

## Repository Structure

``` text
Summer-Internship-Report/
├── Task_16.ipynb
├── Task_17.ipynb
├── Task_18.ipynb
└── README.md
```

## Requirements

Install the main libraries with:

``` bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy shap streamlit jupyter
```

## How to Run

### Option 1: Google Colab

1.  Open the repository on GitHub.
2.  Select the notebook you want to run.
3.  Open or upload it in Google Colab.
4.  Upload the corresponding dataset when prompted by the notebook.
5.  Run the cells from top to bottom.

### Option 2: Jupyter Notebook

1.  Clone the repository:

    ``` bash
    git clone https://github.com/sahilmak1602/Summer-Internship-Report.git
    cd Summer-Internship-Report
    ```

2.  Install the requirements.

3.  Place each dataset in the location expected by its notebook, or
    update the dataset path in the code.

4.  Start Jupyter:

    ``` bash
    jupyter notebook
    ```

5.  Open and run `Task_16.ipynb`, `Task_17.ipynb`, or `Task_18.ipynb`.

## Dataset Notes

The notebooks expect the following datasets:

  Project   Dataset file
  --------- --------------------------
  Task 16   `hotel_bookings.csv`
  Task 17   `city_day.csv`
  Task 18   `Mall_Customers (1).csv`

The dataset files are not shown in the current repository listing. Add
the required datasets before running the notebooks, or update the paths
to match your local files. Ensure you have permission to redistribute
any dataset before uploading it to GitHub.

## Learning Outcomes

Through these projects, the work covers:

-   Data loading, exploration, and preprocessing.
-   Handling missing values and duplicate records.
-   Feature encoding, scaling, and train/test splitting.
-   Classification and regression with Scikit-learn.
-   Hyperparameter tuning and cross-validation.
-   Statistical hypothesis testing and interpretation of p-values.
-   Model evaluation and feature-importance interpretation.
-   Explainable Machine Learning with SHAP.

## Internship

**Organization:** Brainybeam Info-Tech Pvt. Ltd.\
**Domain:** Data Science & Machine Learning

------------------------------------------------------------------------

*This repository is intended for learning, practice, and documentation
of internship project work.*
