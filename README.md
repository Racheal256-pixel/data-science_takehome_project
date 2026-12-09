# Financial Customer Complaint Classification System Using NLP

**Applied Data Science Capstone Project**

## 1. Project Overview

Financial institutions receive customer complaints about services such as bank accounts, credit cards, loans, mortgages and debt collection. Manually sorting these complaints can be time-consuming.

This project develops a Natural Language Processing (NLP) machine learning system that analyses written financial complaints and automatically classifies them into relevant financial product categories.

**Group Members:**
- Orishaba Jenipher
- Nalweyiso Racheal

## 2. Problem Statement

Handling large numbers of financial complaints manually can delay the identification and routing of customer issues. Our system aims to make this process more efficient by automatically predicting the appropriate category from a customer's written complaint.

## 3. Dataset Description

- **Dataset:** Consumer Finance Complaints – 11 Consolidated Categories
- **Source:** Hugging Face Datasets
- **Repository:** `WillisBack/dataset-financial-user-claim`
- **Dataset Link:** https://huggingface.co/datasets/WillisBack/dataset-financial-user-claim
- **Original Data Source:** CFPB Consumer Complaint Dataset, attributed through OpenClassrooms.

The dataset contains written financial complaints classified into 11 categories.

**Input feature:** Complaint text (`text`).

**Target variable:** Complaint category (`label`).

## 4. Data Preparation and Exploratory Data Analysis

The dataset was inspected and prepared before model training.

The preparation process included:
- Checking dataset size, columns and missing values.
- Investigating duplicate records.
- Identifying complaints with conflicting labels.
- Removing ambiguous complaint texts and duplicate texts.
- Creating a stratified 80/20 training and testing split.

After cleaning, the dataset contained **366,798 complaint records**.

Exploratory Data Analysis examined:
- Distribution of complaint categories.
- Complaint word lengths.
- Frequently occurring words and financial terms.

The analysis revealed an imbalance in category distribution, with Credit Reporting and Debt Collection among the largest categories.

## 5. Model Development

The project uses TF-IDF to convert written complaints into numerical features for machine learning.

Two models are being developed and compared:

**1. TF-IDF + Logistic Regression**
- Baseline classification model.
- Developed by Orishaba Jenipher.

**2. TF-IDF + Linear Support Vector Machine (SVM)**
- Second classification model.
- Developed by Nalweyiso Racheal.

Both models use the same cleaned dataset and data split for a fair comparison.

## 6. Model Evaluation

The models are evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

**Baseline Model Results – Logistic Regression**

| Metric | Result |
|---|---:|
| Accuracy | 81.83% |
| Weighted F1-score | 0.82 |
| Macro F1-score | 0.67 |

The baseline model performed well in categories such as Mortgage, Student Loan, Credit Reporting and Debt Collection. It showed weaker performance in smaller categories, particularly Other Financial Service.

The Linear SVM results will be added after evaluation.

## 7. Application and Deployment

The project will include a Streamlit web application where users can enter a financial complaint and receive a predicted complaint category.

The selected trained model will be hosted on Hugging Face Hub and integrated into the application.

**Project Links:**
- GitHub Repository: https://github.com/Racheal256-pixel/data-science_takehome_project
- Live Application: To be added.
- Hugging Face Model: To be added.
- Video Presentation: To be added.

## 8. Limitations and Responsible Use

- The dataset is based on US consumer financial complaints and may not represent all financial complaint patterns in Uganda.
- Some complaint categories contain fewer records than others, affecting classification performance.
- Similar financial terms may cause confusion between categories.
- The system is intended to support complaint classification and should not replace human review.

## 9. Team Contributions

**Orishaba Jenipher**
- Dataset collection and inspection.
- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- TF-IDF and Logistic Regression model development.
- Model evaluation and documentation.

**Nalweyiso Racheal**
- TF-IDF and Linear SVM model development.
- Model comparison and error analysis.
- Streamlit application development.
- Hugging Face model hosting and application deployment.

Both members contribute to project testing, documentation and presentation.

## 10. Tools and Technologies

- Python
- Google Colab
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Hugging Face
- Streamlit
- Git and GitHub
