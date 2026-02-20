# 📉 Customer Churn Prediction

A machine learning project to predict customer churn for a telecom company using classification models and explainable AI techniques.

---

## 📌 Problem Statement

Customer churn is one of the biggest challenges in the telecom industry. Losing a customer is far more expensive than retaining one. This project aims to predict which customers are likely to churn so that businesses can take proactive retention actions.

---

## 📂 Dataset

- **Source:** [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers, 21 features
- **Target Variable:** `Churn` (Yes / No)
- **Class Distribution:** 73.5% No Churn, 26.5% Churn (Imbalanced)

---

## 🔍 Exploratory Data Analysis

Key findings from EDA:

- Customers with **lower tenure** are significantly more likely to churn
- Customers with **higher monthly charges** show higher churn rates
- **Month-to-month contract** customers churn the most compared to one-year or two-year contract customers
- Two-year contract customers are the most loyal

---

## ⚙️ Data Preprocessing

- Converted `TotalCharges` from string to numeric
- Dropped irrelevant column: `customerID`
- Applied **Label Encoding** for binary categorical columns
- Applied **One-Hot Encoding** for multi-class categorical columns
- Applied **Standard Scaling** on `tenure`, `MonthlyCharges`, `TotalCharges`
- Used **SMOTE** to handle class imbalance — balanced from 1,496 to 4,138 churn samples

---

## 🤖 Models Used

| Model | ROC-AUC | Accuracy |
|---|---|---|
| Logistic Regression | **0.849** 🏆 | 76% |
| Random Forest | 0.834 | 78% |
| XGBoost | 0.833 | 78% |

**Best Model:** Logistic Regression with ROC-AUC of **0.849**

> ROC-AUC was used as the primary metric instead of accuracy because of the imbalanced nature of the dataset.

---

## 📊 Visualizations

- Churn Distribution (Count Plot)
- Tenure vs Churn (Box Plot)
- Monthly Charges vs Churn (Box Plot)
- Contract Type vs Churn (Count Plot)
- Correlation Heatmap
- Confusion Matrix (All 3 Models)
- ROC Curve Comparison
- Feature Importance — Random Forest & XGBoost
- Precision-Recall Curve

---

## 🔎 Model Explainability — SHAP

Used **SHAP (SHapley Additive Explanations)** to interpret the XGBoost model:

- **Summary Plot** — Top features driving churn globally
- **Beeswarm Plot** — Feature impact distribution across all customers
- **Waterfall Plot** — Individual customer prediction explanation
- **Force Plot** — Visual push/pull of features for a single prediction

**Top Churn Drivers (SHAP):** `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract type`

---

## 💡 Business Insights

- Target **new customers (low tenure)** with loyalty programs early on
- Offer **discounts or plan downgrades** to high monthly charge customers
- Encourage customers to switch from **month-to-month to long-term contracts**
- Proactively reach out to customers identified as high churn risk by the model

---

## 🛠️ Tech Stack

- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, XGBoost, Imbalanced-learn, SHAP, Matplotlib, Seaborn
- **Environment:** Google Colab

---

## 📁 Project Structure

```
customer-churn-prediction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebook/
│   └── Customer_Churn_Prediction.ipynb
└── README.md
```

---

## 🚀 How to Run

1. Clone the repository
   ```bash
   git clone https://github.com/yourusername/customer-churn-prediction.git
   ```
2. Install required libraries
   ```bash
   pip install pandas numpy scikit-learn xgboost imbalanced-learn shap matplotlib seaborn
   ```
3. Open the notebook
   ```bash
   jupyter notebook Customer_Churn_Prediction.ipynb
   ```

---

## 📈 Conclusion

This project successfully built an end-to-end churn prediction pipeline. Logistic Regression achieved the best ROC-AUC of 0.849. SHAP values provided explainability to the model, making predictions interpretable for business stakeholders. The insights derived can directly help telecom companies reduce customer churn through targeted retention strategies.
