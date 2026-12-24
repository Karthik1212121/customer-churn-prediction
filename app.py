
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load trained model and feature columns
@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "churn_model.pkl")
    features = joblib.load(BASE_DIR / "feature_columns.pkl")
    return model, features

model, feature_columns = load_model()

# Sidebar navigation
st.sidebar.title("📊 Churn Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Customer Churn Prediction",
        "Data Analysis Dashboard",
        "Model Performance"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    "Machine Learning Project\n\n"
    "Telco Customer Churn Prediction\n\n"
    "Developed by Karthik"
)

# ==========================================
# PAGE 1: CUSTOMER CHURN PREDICTION
# ==========================================

if page == "Customer Churn Prediction":

    st.title("📊 Customer Churn Prediction")
    st.write(
        "Predict customer churn using machine learning "
        "and identify customers who may require retention support."
    )

    st.divider()
    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### Personal Details")

        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        senior = st.selectbox(
            "Senior Citizen", ["No", "Yes"]
        )

        partner = st.selectbox(
            "Partner", ["No", "Yes"]
        )

        dependents = st.selectbox(
            "Dependents", ["No", "Yes"]
        )

        tenure = st.slider(
            "Tenure (Months)", 0, 72, 12
        )

        phone = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        if phone == "Yes":
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No", "Yes"]
            )
        else:
            multiple_lines = "No phone service"

    with col2:
        st.markdown("### Internet Services")

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        def service_input(label):
            if internet == "No":
                return "No internet service"
            return st.selectbox(label, ["No", "Yes"])

        security = service_input("Online Security")
        backup = service_input("Online Backup")
        protection = service_input("Device Protection")
        support = service_input("Technical Support")
        streaming_tv = service_input("Streaming TV")
        streaming_movies = service_input("Streaming Movies")

    with col3:
        st.markdown("### Billing Details")

        contract = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=150.0,
            value=70.0
        )

        total = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=840.0
        )

    st.divider()

    if st.button(
        "Predict Customer Churn",
        type="primary",
        width="stretch"
    ):

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        customer = customer[feature_columns]

        prediction = model.predict(customer)[0]

        probability = float(
            model.predict_proba(customer)[0][1]
        )

        st.subheader("Prediction Results")

        if probability >= 0.70:
            risk = "High"
        elif probability >= 0.30:
            risk = "Medium"
        else:
            risk = "Low"

        result1, result2, result3 = st.columns(3)

        result1.metric(
            "Prediction",
            "Churn" if prediction == 1 else "Retained"
        )

        result2.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

        result3.metric("Risk Level", risk)

        st.progress(probability)

        if prediction == 1:
            st.error(
                "The model predicts that this customer "
                "is likely to churn."
            )
        else:
            st.success(
                "The model predicts that this customer "
                "is likely to remain."
            )

        st.subheader("Retention Recommendations")

        if risk == "High":
            st.markdown("""
            - Contact the customer proactively.
            - Consider personalized retention offers.
            - Review customer service concerns.
            - Offer suitable contract alternatives.
            """)

        elif risk == "Medium":
            st.markdown("""
            - Monitor customer satisfaction.
            - Provide personalized service recommendations.
            - Consider loyalty benefits.
            """)

        else:
            st.markdown("""
            - Maintain service quality.
            - Encourage customer loyalty.
            - Continue regular customer engagement.
            """)

        st.caption(
            "Risk categories are illustrative thresholds. "
            "Predictions are estimates, not guarantees."
        )

# ==========================================
# PAGE 2: DATA ANALYSIS DASHBOARD
# ==========================================

elif page == "Data Analysis Dashboard":

    st.title("📈 Customer Churn Analysis")

    df = pd.read_csv(BASE_DIR / "customer_churn.csv")

    total_customers = len(df)
    churned = int((df["Churn"] == "Yes").sum())
    retained = int((df["Churn"] == "No").sum())
    churn_rate = churned / total_customers

    a, b, c, d = st.columns(4)

    a.metric("Total Customers", f"{total_customers:,}")
    b.metric("Churned Customers", f"{churned:,}")
    c.metric("Retained Customers", f"{retained:,}")
    d.metric("Churn Rate", f"{churn_rate:.2%}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Customer Churn Distribution")
        st.image(str(BASE_DIR / "churn_distribution.png"),
                 width="stretch")

        st.subheader("Monthly Charges vs Churn")
        st.image(str(BASE_DIR / "monthly_charges_churn.png"),
                 width="stretch")

    with col2:
        st.subheader("Contract Type vs Churn")
        st.image(str(BASE_DIR / "contract_churn.png"),
                 width="stretch")

        st.subheader("Customer Tenure vs Churn")
        st.image(str(BASE_DIR / "tenure_churn.png"),
                 width="stretch")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), width="stretch")

# ==========================================
# PAGE 3: MODEL PERFORMANCE
# ==========================================


elif page == "Model Performance":

    st.title("🤖 Machine Learning Model Performance")

    # Load evaluation results
    results = pd.read_csv(BASE_DIR / "model_results.csv")
    test_results = pd.read_csv(BASE_DIR / "test_results.csv")

    best = results.sort_values(
        "ROC AUC", ascending=False
    ).iloc[0]

    test = test_results.iloc[0]

    st.success(f"Best Performing Model: {best['Model']}")

    st.caption(
        "Model selection is based on the highest mean "
        "ROC AUC from 5-fold cross-validation."
    )

    st.divider()

    # Cross-validation performance
    st.subheader("Cross-Validation Performance")

    st.write(
        "Average performance across 5 folds "
        "of the training dataset."
    )

    a, b, c, d, e = st.columns(5)

    a.metric("Accuracy", f"{best['Accuracy']:.2%}")
    b.metric("Precision", f"{best['Precision']:.2%}")
    c.metric("Recall", f"{best['Recall']:.2%}")
    d.metric("F1 Score", f"{best['F1 Score']:.2%}")
    e.metric("ROC AUC", f"{best['ROC AUC']:.3f}")

    st.divider()

    # Final test performance
    st.subheader("Final Test Performance")

    st.write(
        "Performance of the selected model "
        "on the unseen 20% test dataset."
    )

    a, b, c, d, e = st.columns(5)

    a.metric("Accuracy", f"{test['Accuracy']:.2%}")
    b.metric("Precision", f"{test['Precision']:.2%}")
    c.metric("Recall", f"{test['Recall']:.2%}")
    d.metric("F1 Score", f"{test['F1 Score']:.2%}")
    e.metric("ROC AUC", f"{test['ROC AUC']:.3f}")

    st.divider()

    # Model comparison
    st.subheader("Cross-Validation Model Comparison")

    st.dataframe(
        results,
        width="stretch",
        hide_index=True
    )

    st.subheader("Model Comparison Chart")

    st.image(
        str(BASE_DIR / "model_comparison.png"),
        width="stretch"
    )

    st.divider()

    # Test evaluation charts
    st.subheader("Final Test Evaluation Charts")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Confusion Matrix")

        st.image(
            str(BASE_DIR / "confusion_matrix.png"),
            width="stretch"
        )

    with col2:
        st.markdown("### ROC Curve")

        st.image(
            str(BASE_DIR / "roc_curve.png"),
            width="stretch"
        )

    st.info(
        "Logistic Regression, Decision Tree and Random Forest "
        "were compared using 5-fold cross-validation. "
        "The selected model was then evaluated on unseen "
        "test data."
    )

    st.caption(
        "Cross-validation and test metrics may differ "
        "because they are calculated using different "
        "data subsets."
    )



    
# Footer
st.divider()
st.caption(
    "Customer Churn Prediction | Python | "
    "Scikit-learn | Streamlit | Developed by Karthik"
)
