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
- **Original Data Source & Licence:** Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database (Public Domain, U.S. Government work; attributed via OpenClassrooms).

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

| Metric | Notebook Baseline Run | Re-evaluated on Shared Test Split (`73,360` rows) |
|---|---:|---:|
| Accuracy | 81.83% | 81.74% |
| Weighted F1-score | 0.82 | 0.8237 |
| Macro F1-score | 0.67 | 0.6750 |

The baseline model performed well in categories such as Mortgage, Student Loan, Credit Reporting and Debt Collection. It showed weaker performance in smaller categories, particularly Other Financial Service.

**Model Comparison on the Same Test Set (`73,360` complaints)**

After tuning regularization strength `C` on a 10% stratified validation slice (`29,344` rows) of the training data (`C=0.25` achieved the highest validation Macro F1 of `0.6830`), the final **TF-IDF + Linear SVM** model was refitted on the full `293,438`-row training split and evaluated on the identical `73,360`-row test split:

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1-Score |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression (Baseline) | 81.74% | 0.6435 | **0.7253** | 0.6750 | 0.8237 |
| **TF-IDF + Linear SVM (`C=0.25`)** | **83.34%** | **0.6708** | 0.7022 | **0.6835** | **0.8355** |

- **Selected Final Model:** **TF-IDF + Linear SVM (`C=0.25`)**, which outperformed Logistic Regression on Accuracy (**+1.60%**, `83.34%` vs. `81.74%`), Macro F1 (**0.6835** vs. **0.6750**), and Weighted F1 (**0.8355** vs. **0.8237**).
- Strongest Linear SVM categories: **Mortgage** (`0.93` F1), **Credit reporting** (`0.87` F1), **Student loan** (`0.87` F1), **Debt collection** (`0.84` F1), **Bank account** (`0.82` F1), and **Credit card** (`0.81` F1).
- Evaluation artifacts: [outputs/model_comparison.csv](outputs/model_comparison.csv), [outputs/svm_classification_report.txt](outputs/svm_classification_report.txt), and [outputs/svm_confusion_matrix.png](outputs/svm_confusion_matrix.png).

### Error Analysis *(Nalweyiso Racheal)*

Out of `73,360` test complaints, Linear SVM misclassified `12,220` records (`outputs/error_analysis.csv` and `outputs/top_confusions.csv`). The most frequent confusion pairs and root causes were:

1. **Credit reporting ↔ Debt collection (`1,421` Credit reporting → Debt collection; `994` Debt collection → Credit reporting):**
   - *Cause:* Many disputes involve a debt collector reporting an alleged debt to credit bureaus (e.g., complaints naming Equifax alongside disputed debts). Because both topics appear together, the model often confuses the primary product label.
2. **Multi-product narratives involving Student Loans (`293` Debt collection → Student loan; `271` Credit reporting → Student loan):**
   - *Cause:* Complaints about defaulted student loans (e.g., naming *Navient* or *Sallie Mae*) filed under *Debt collection* or *Credit reporting* contain strong student-loan terminology, causing the model to predict *Student loan*.
3. **Bank account ↔ Money transfer (`411` Credit card → Bank account; `353` Bank account → Credit card; `217` Bank account → Money transfer):**
   - *Cause:* Wire transfers or crypto-to-bank withdrawals (e.g., mentioning Coinbase wires into a checking account) share overlapping banking and transfer keywords.
4. **Consumer Loan ↔ Vehicle loan or lease (`288` / `281` cases) and Payday loan:**
   - *Cause:* General installment loans and auto loans share vocabulary such as monthly payments, interest rates, and repayment plans.

## 7. Application and Deployment

The deployed Streamlit web application ([app.py](app.py)) loads the trained **TF-IDF + Linear SVM** pipeline from Hugging Face Hub, accepts either typed/pasted complaint text or uploaded PNG/JPG screenshots (via `tesseract-ocr` / `pytesseract` text extraction), validates user input (rejecting empty, short, numeric/symbol-only, or oversized text), and presents the predicted financial category and top matching scores for both desktop and mobile users.

**Project Links:**
- GitHub Repository: https://github.com/Racheal256-pixel/data-science_takehome_project
- Live Application: https://data-sciencetakehomeproject-nj3sh5wusqf7ufhkkasncu.streamlit.app/
- Hugging Face Model: https://huggingface.co/NalweyisoRacheal/financial-complaint-svm
- Video Presentation: To be added.

## 8. Limitations, Responsible Use & Possible Improvements

- **Potential Harm from Mistakes:** Misclassifying urgent complaints (such as wrongful foreclosure, debt harassment, or unauthorized transfers) can route them to the wrong department and delay time-sensitive consumer assistance. Therefore, the application is intended for **triage support** and should not replace human review on critical or low-confidence cases.
- **Data & Geographic Bias:** The dataset reflects U.S. consumer complaints submitted to the CFPB (predominantly in English with `XXXX` privacy masking) and may not fully represent local financial complaint patterns or terminology in Uganda.
- **Class Imbalance:** Dominant categories such as *Credit reporting* (`110,182` records) heavily outnumber minority categories such as *Other financial service* (`305` records), lowering minority-class F1 scores.
- **Vocabulary Overlap & Bag-of-Words Limits:** TF-IDF ignores deeper sentence context when complaints span multiple products (e.g., a student loan in collections).
- **Possible Improvements:** Fine-tuning a transformer model (such as DistilBERT or FinBERT) for stronger context awareness, adding a confidence threshold that flags ambiguous complaints for manual review, and collecting localized complaint examples.

## 9. How to Run Locally

```bash
git clone https://github.com/Racheal256-pixel/data-science_takehome_project.git
cd data-science_takehome_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Train Linear SVM, compare with Logistic Regression, and export error analysis
python src/train_svm.py --train-baseline

# Run the Streamlit app (set HF_REPO_ID to your Hugging Face model repository)
$env:HF_REPO_ID="<your-hf-username>/<your-model-repo>"
streamlit run app.py
```

## 10. Team Contributions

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

## 11. Acknowledgements & Sources

We gratefully acknowledge the following datasets, platforms, and open-source tools used in this project:

- **Hugging Face Dataset (`WillisBack/dataset-financial-user-claim`):** We used the 11-category consumer financial complaints dataset hosted on Hugging Face Datasets ([WillisBack/dataset-financial-user-claim](https://huggingface.co/datasets/WillisBack/dataset-financial-user-claim)), attributed via OpenClassrooms.
- **Original Data Source — Consumer Financial Protection Bureau (CFPB):** All underlying complaint narratives originate from the official [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) (Public Domain, U.S. Government work).
- **Tools & Libraries:** Python, Google Colab, Pandas, NumPy, Scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `LinearSVC`), Matplotlib, Seaborn, Hugging Face (`datasets`, `huggingface_hub`), Streamlit, Git and GitHub.
