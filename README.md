# Customer Churn Prediction

An end-to-end machine learning project that predicts telecom customer churn, analyzes customer behavior, and provides retention recommendations through an interactive Streamlit application.

## Live Application

[Launch Customer Churn Prediction App](https://customer-churn-ml-karthik1212121.streamlit.app)
## Project Objective

Identify customers who are likely to discontinue telecom services and help businesses make data-driven customer retention decisions.

## Dataset Overview

- Total customers: 7,043
- Churned customers: 1,869
- Retained customers: 5,174
- Churn rate: 26.54%

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Project Workflow

1. Data collection and preprocessing
2. Exploratory data analysis
3. Feature engineering and encoding
4. Machine learning model training
5. Five-fold cross-validation
6. Model selection using ROC AUC
7. Evaluation on unseen test data
8. Interactive Streamlit application development

## Machine Learning Models

- Logistic Regression
- Decision Tree
- Random Forest

Logistic Regression was selected based on the highest mean ROC AUC during cross-validation.

## Model Performance

| Metric | Cross-Validation | Test Dataset |
|---|---:|---:|
| Accuracy | 80.25% | 80.38% |
| Precision | 65.40% | 64.85% |
| Recall | 54.78% | 57.22% |
| F1 Score | 59.60% | 60.80% |
| ROC AUC | 0.846 | 0.836 |

## Application Features

### Customer Churn Prediction

- Interactive customer information form
- Customer churn classification
- Churn probability estimation
- Customer risk categorization
- Retention recommendations

### Data Analysis Dashboard

- Customer churn distribution
- Contract type analysis
- Monthly charges analysis
- Customer tenure analysis
- Dataset preview

### Model Performance Dashboard

- Cross-validation results
- Final test performance
- Model comparison chart
- Confusion matrix
- ROC curve

## Key Business Insights

- Month-to-month customers show higher churn.
- Customers with shorter tenure tend to churn more frequently.
- Churned customers generally have higher monthly charges.
- Long-term contracts are associated with better customer retention.

## Model Limitations

The model identifies approximately 57% of actual churners on the test dataset. Further improvements could include threshold optimization and additional feature engineering.

Predictions are estimates, not guarantees.

## How to Run Locally

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Future Improvements

- Batch customer churn prediction
- Model explainability using SHAP
- Hyperparameter optimization
- Improved churn detection
- Cloud deployment

## Author

Karthik

Machine Learning and Data Analytics Project
