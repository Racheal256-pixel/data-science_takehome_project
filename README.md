# Financial Customer Complaint Classification System Using NLP

> **Applied Data Science Capstone Project**
> Developing a machine learning application that analyses written consumer financial complaints and automatically classifies them into relevant categories to help organisations manage customer feedback efficiently.

---

## Quick Links

| Resource | Link |
| :--- | :--- |
| **GitHub Repository** | https://github.com/Racheal256-pixel/data-science_takehome_project |
| **Live Hosted Application** | `[Add Streamlit Community Cloud / Public App URL]` |
| **Hugging Face Model Repository** | `[Add Hugging Face Hub Model URL]` |
| **Video Presentation (<= 15 min)** | `[Add Unlisted YouTube or Public Google Drive Link]` |
| **Group Members** | **Orishaba Jenipher** & **Nalweyiso Racheal** |

---

## 1. Problem Definition

Financial institutions, regulators, and consumer advocacy teams receive thousands of free-text consumer complaints every day covering mortgages, credit reporting, debt collection, credit cards, student loans, and banking services.

- **Who it affects:**
  - **Consumers**, who face delays when complaints are misrouted or stuck in manual triage queues.
  - **Customer support and compliance teams**, who spend significant manual effort reading unstructured complaint narratives and assigning them to the right department.
- **How our solution helps:**
  - This project builds and deploys an NLP text classification system that predicts the financial product category directly from a consumer's complaint narrative.
  - By surfacing fast, consistent category predictions through a public web application, non-technical staff can triage and route complaints more efficiently while retaining human review for borderline cases.

---

## 2. Dataset & Data Preparation

### Data Source & Licence
- **Dataset:** Consumer Complaint Database — Consumer Financial Protection Bureau (CFPB)
- **Official Source:** [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
- **Licence / Terms:** Public Domain (U.S. Government work; verify current dataset terms on the CFPB portal).

### Inspection, Cleaning & Preprocessing *(Handled by Member 1)*
1. **Collection & Inspection:** Loaded the CFPB dataset into Python and inspected columns, data types, missing values, class distribution, and dataset size, focusing on the complaint text (`Consumer complaint narrative`) and target category (`Product`).
2. **Data Cleaning:**
   - Removed records with missing complaint narratives or missing product labels.
   - Removed duplicate complaint narratives where appropriate.
   - Normalized and cleaned complaint text (handling whitespace, casing, punctuation/noise, and CFPB redaction placeholders such as `XXXX`).
3. **Train / Validation / Test Splitting:**
   - Split the cleaned dataset into **training**, **validation**, and **test** sets using **stratified splitting** so class proportions remain consistent across all splits.
   - Both the baseline model and the advanced model use the **exact same data split** for a fair comparison.

---

## 3. Exploratory Data Analysis (EDA) *(Handled by Member 1)*

The EDA notebook explores:
- **Class Distribution:** Frequency and percentage breakdown across CFPB financial product categories (highlighting any class imbalance).
- **Complaint Text Length Analysis:** Word and character count distributions across categories.
- **Key Findings:**
  1. `[Insight 1 — e.g., top dominant categories vs. minority classes and imbalance ratio]`
  2. `[Insight 2 — e.g., narrative length patterns, frequent CFPB redaction tokens, or domain terms]`

*(Add generated EDA charts in `reports/figures/` or link them directly from your EDA notebook.)*

---

## 4. Methodology & Models

### Text Representation
- **TF-IDF (Term Frequency–Inverse Document Frequency):** Converts cleaned complaint narratives into weighted n-gram feature vectors, emphasizing informative financial terms while down-weighting common words.

### Models Compared
1. **Baseline Model — TF-IDF + Logistic Regression** *(Handled by Member 1)*
   - Serves as an interpretable linear baseline trained and tuned on the shared training/validation split.
2. **Advanced Model — TF-IDF + Linear SVM (`LinearSVC`)** *(Handled by Member 2)*
   - Linear Support Vector Machine suited for high-dimensional sparse text features, trained and evaluated on the identical split.

### Model Hosting
- Trained model artifacts are **not committed to GitHub**.
- The final trained pipeline is hosted on the **Hugging Face Hub** and downloaded dynamically at runtime by the Streamlit web application.

---

## 5. Results, Model Comparison & Error Analysis

### Model Comparison on the Same Test Set
*(Update with actual observed metrics once both models have been evaluated on the shared test split.)*

| Model | Accuracy | Precision (Macro / Weighted) | Recall (Macro / Weighted) | F1-Score (Macro / Weighted) |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression *(Baseline)* | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| TF-IDF + Linear SVM *(Advanced)* | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

### Classification Report & Confusion Matrix
- Full per-class precision, recall, F1-score, and confusion matrices are generated during evaluation (`src/train_svm.py` and the baseline notebook) to inspect performance across both majority and minority product classes.

### Error Analysis *(Handled by Member 2)*
Misclassified examples from the shared test set are exported (`outputs/error_analysis.csv`) and examined to identify root causes, such as:
- Overlapping terminology between closely related products (e.g., *Credit reporting* vs. *Debt collection* or *Credit card*).
- Heavy CFPB redaction (`XXXX`) removing key context.
- Short or ambiguous narratives that mention multiple financial products.

---

## 6. Responsible Use, Bias & Limitations

- **Potential Harm from Mistakes:**
  - Misclassifying an urgent complaint (such as wrongful foreclosure, fraud, or active debt harassment) can route it to the wrong queue and delay time-sensitive consumer assistance.
  - Because of this risk, the tool is intended for **decision support / triage assistance**, not fully autonomous final decisions without human oversight.
- **Data Bias:**
  - **Self-reporting & selection bias:** The CFPB dataset reflects consumers who are aware of the CFPB and able to submit complaints online, which may underrepresent some demographics.
  - **Language & redaction bias:** Narratives are predominantly in English and contain `XXXX` redactions for privacy.
  - **Class imbalance:** Dominant categories receive more training examples, which can lower recall on rarer product categories.
- **Limitations & Future Improvements:**
  - Bag-of-words / TF-IDF ignores word order and deeper semantic context; fine-tuning a domain transformer (e.g., DistilBERT or FinBERT) could improve disambiguation on overlapping classes.
  - Adding confidence thresholds to flag low-margin predictions for human review.

---

## 7. Repository Structure

```text
.
├── app.py                   # Streamlit web application (loads model from Hugging Face Hub)
├── requirements.txt         # Python dependencies
├── .gitignore               # Excludes models, raw data, virtual envs, and secrets
├── README.md                # Project documentation (this file)
├── notebooks/               # Jupyter notebooks for inspection, cleaning, EDA, and baseline model
├── src/
│   ├── train_svm.py         # TF-IDF + Linear SVM training, baseline comparison, and error analysis
│   └── upload_to_hf.py      # Script to upload trained model artifacts to Hugging Face Hub
├── data/                    # Local data folder (raw/large datasets ignored by git)
└── outputs/                 # Saved evaluation reports, confusion matrix, and error analysis samples
```

---

## 8. How to Run the Project Locally

### 1. Clone the repository & install dependencies
```bash
git clone https://github.com/Racheal256-pixel/data-science_takehome_project.git
cd data-science_takehome_project
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Prepare data & baseline *(Member 1 notebooks)*
Run the data inspection, cleaning/splitting, EDA, and baseline Logistic Regression notebooks in `notebooks/` to generate the shared `train.csv`, `val.csv`, and `test.csv` splits inside `data/processed/`.

### 3. Train & evaluate the Linear SVM model *(Member 2)*
```bash
python src/train_svm.py \
  --train-path data/processed/train.csv \
  --val-path data/processed/val.csv \
  --test-path data/processed/test.csv \
  --text-col narrative \
  --label-col product \
  --baseline-model models/baseline_logreg.joblib
```

### 4. Upload the trained model to Hugging Face Hub
Set your Hugging Face token via environment variable (never commit tokens to git):
```powershell
$env:HF_TOKEN="your_huggingface_write_token"
python src/upload_to_hf.py --repo-id <your-username>/<your-model-repo> --model-path models/linear_svm_pipeline.joblib
```

### 5. Run the Streamlit application
```powershell
$env:HF_REPO_ID="<your-username>/<your-model-repo>"
streamlit run app.py
```

---

## 9. Team Contributions

Both members participated in testing, documentation, final presentation preparation, and understanding the end-to-end system.

### Member 1 (`[Assign Name: Orishaba Jenipher or Nalweyiso Racheal]`) — Data Preparation, EDA & Baseline Model
- Obtained and inspected the CFPB dataset (columns, types, missing values, size).
- Cleaned and preprocessed complaint narratives and product labels; removed missing/duplicate records.
- Conducted Exploratory Data Analysis (class distribution, text lengths, visualizations, and insights).
- Created the shared stratified train / validation / test split.
- Built, trained, evaluated, and saved the baseline **TF-IDF + Logistic Regression** model.
- Documented the data source, preprocessing pipeline, EDA findings, and baseline results.

### Member 2 (`[Assign Name: Orishaba Jenipher or Nalweyiso Racheal]`) — Advanced Model, Application Development & Deployment
- Trained and tuned the advanced **TF-IDF + Linear SVM** model using the exact same prepared data split.
- Compared the Linear SVM model against the Logistic Regression baseline on the shared test set.
- Performed error analysis on misclassified complaint examples and documented likely causes.
- Built the responsive **Streamlit** web application with user-friendly prediction output and strict input validation (empty, too short, or invalid text).
- Hosted the trained model on **Hugging Face Hub** and integrated dynamic model loading into the app.
- Tested the live application across desktop and mobile viewports and deployed it publicly.

---

## 10. Sources & Acknowledgements

- **Dataset:** Consumer Financial Protection Bureau (CFPB), *Consumer Complaint Database* — https://www.consumerfinance.gov/data-research/consumer-complaints/
- **Libraries & Platforms:**
  - [scikit-learn](https://scikit-learn.org/) (`TfidfVectorizer`, `LogisticRegression`, `LinearSVC`, evaluation metrics)
  - [Hugging Face Hub](https://huggingface.co/) (`huggingface_hub` for model hosting and retrieval)
  - [Streamlit](https://streamlit.io/) (web interface and public deployment)
  - [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/)
