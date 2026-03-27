# 🏦 Loan Repayment Predictor

An AI-powered web application that predicts the likelihood of a borrower paying back a loan. This project uses machine learning to perform risk assessment based on personal and financial data.

##  Features
* **Automated Preprocessing**: Handles categorical encoding and numerical scaling using a `ColumnTransformer` pipeline.
* **Class Imbalance Handling**: Uses **SMOTE** (Synthetic Minority Over-sampling Technique) to ensure the model isn't biased toward one outcome.
* **Model Comparison**: Trains and evaluates Logistic Regression, Decision Trees, and Random Forest.
* **Interactive UI**: A clean Streamlit dashboard for real-time predictions.

## Tech Stack
* **Language:** Python
* **ML Libraries:** Scikit-Learn, Imbalanced-Learn (SMOTE)
* **Data Handling:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **Deployment:** Streamlit



## 📊 Model Performance
The project compares three models. Based on current training:
* **Random Forest**: (0.8843254308966084)
* **Logistic Regression**: (0.8631636009791345)
* **Decision Tree**: (0.8323215386014)

*The Random Forest model is currently saved as `loan_model.pkl` for production use.*

