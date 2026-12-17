
import streamlit as st
import pandas as pd
import requests
import plotly.express as px

# Page Configuration
st.set_page_config(
    page_title="CardioCare Analytics",
    page_icon="❤️",
    layout="wide"
)

# Load Dataset
df = pd.read_csv("heart.csv")
df.columns = df.columns.str.strip()

# Sidebar
st.sidebar.title("❤️ CARDIOCARE")
st.sidebar.caption("HEART HEALTH ANALYTICS")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Heart Prediction", "Patient Records"]
)

st.sidebar.divider()
st.sidebar.info("Machine Learning: Random Forest Classifier")


# DASHBOARD
if page == "Dashboard":

    st.title("❤️ CardioCare Dashboard")
    st.write("Heart disease analysis and patient health monitoring.")
    st.divider()

    total_patients = len(df)
    disease_cases = (df["target"] == 1).sum()
    normal_cases = (df["target"] == 0).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Patients", total_patients)
    col2.metric("Heart Disease Cases", int(disease_cases))
    col3.metric("Normal Cases", int(normal_cases))
    col4.metric("Average Age", round(df["age"].mean(), 1))

    st.divider()
    st.subheader("Heart Disease Distribution")

    result_data = pd.DataFrame({
        "Health Status": ["YES", "NO"],
        "Patients": [disease_cases, normal_cases]
    })

    fig1 = px.pie(
        result_data,
        names="Health Status",
        values="Patients",
        hole=0.45,
        title="Patient Health Distribution"
    )

    st.plotly_chart(fig1, use_container_width=True)

    left, right = st.columns(2)

    with left:

        st.subheader("Age Analysis")

        fig2 = px.histogram(
            df,
            x="age",
            color="target",
            barmode="group",
            title="Age-wise Heart Disease Analysis"
        )

        st.plotly_chart(fig2, use_container_width=True)

    with right:

        st.subheader("Cholesterol Analysis")

        fig3 = px.box(
            df,
            x="target",
            y="chol",
            color="target",
            title="Cholesterol vs Heart Disease"
        )

        st.plotly_chart(fig3, use_container_width=True)

    st.divider()
    st.subheader("Heart Rate Analysis")

    fig4 = px.scatter(
        df,
        x="age",
        y="thalach",
        color="target",
        size="chol",
        title="Age vs Maximum Heart Rate"
    )

    st.plotly_chart(fig4, use_container_width=True)


# HEART PREDICTION
elif page == "Heart Prediction":

    st.title("🔬 Heart Disease Prediction")
    st.write("Enter patient details to predict heart disease.")
    st.divider()

    with st.form("heart_prediction_form"):

        st.subheader("Patient Information")

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Patient Age",
                min_value=1,
                max_value=120,
                value=30
            )

            sex = st.selectbox(
                "Sex",
                [0, 1],
                format_func=lambda x: "Female (0)" if x == 0 else "Male (1)"
            )

            chol = st.number_input(
                "Cholesterol",
                min_value=0,
                value=200
            )

            fbs = st.selectbox("Fasting Blood Sugar", [0, 1])
            restecg = st.selectbox("Resting ECG", [0, 1, 2])
            exang = st.selectbox("Exercise Induced Angina", [0, 1])

        with col2:

            slope = st.selectbox("Slope", [0, 1, 2])
            ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3, 4])
            thal = st.selectbox("Thal", [0, 1, 2, 3])

            thalach = st.number_input(
                "Maximum Heart Rate",
                min_value=0,
                value=150
            )

            oldpeak = st.number_input(
                "Oldpeak",
                min_value=0.0,
                value=1.0
            )

        predict = st.form_submit_button(
            "❤️ Predict",
            use_container_width=True
        )

    if predict:

        patient_data = {
            "age": int(age),
            "sex": int(sex),
            "chol": int(chol),
            "fbs": int(fbs),
            "restecg": int(restecg),
            "exang": int(exang),
            "slope": int(slope),
            "ca": int(ca),
            "thal": int(thal),
            "thalach": int(thalach),
            "oldpeak": float(oldpeak)
        }

        try:

            response = requests.post(
                "http://127.0.0.1:8000/predict-heart-disease",
                json=patient_data,
                timeout=30
            )

            result = response.json()

            if response.status_code != 200:

                st.error("Prediction API Error")
                st.json(result)

            else:

                prediction = int(
                    result["prediction_result"]["prediction"]
                )

                probability = result["probability"]

                st.divider()
                st.subheader("Prediction Result")

                if prediction == 1:

                    st.error("❤️ Heart Disease: YES")

                elif prediction == 0:

                    st.success("✅ Heart Disease: NO")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "NO Probability",
                        str(probability["no_heart_disease"]) + "%"
                    )

                with col2:

                    st.metric(
                        "YES Probability",
                        str(probability["heart_disease"]) + "%"
                    )

                st.divider()
                st.subheader("Patient Details")

                st.dataframe(
                    pd.DataFrame([result["patient"]]),
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Prediction generated by Random Forest Classifier. "
                    "For educational purposes only, not a medical diagnosis."
                )

        except requests.exceptions.ConnectionError:

            st.error("FastAPI is not running. Start the API first.")

        except requests.exceptions.Timeout:

            st.error("API request timed out.")

        except Exception as error:

            st.error(f"Prediction Error: {error}")


# PATIENT RECORDS
elif page == "Patient Records":

    st.title("📋 Heart Patient Records")
    st.write("View and filter patient health information.")
    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        age_group = st.selectbox(
            "Filter by Age",
            ["All", "Below 30", "30 to 50", "Above 50"]
        )

    with col2:

        disease_status = st.selectbox(
            "Heart Disease Status",
            ["All", "YES", "NO"]
        )

    records = df.copy()

    if age_group == "Below 30":

        records = records[records["age"] < 30]

    elif age_group == "30 to 50":

        records = records[
            (records["age"] >= 30) &
            (records["age"] <= 50)
        ]

    elif age_group == "Above 50":

        records = records[records["age"] > 50]

    if disease_status == "YES":

        records = records[records["target"] == 1]

    elif disease_status == "NO":

        records = records[records["target"] == 0]

    st.divider()

    col1, col2 = st.columns(2)

    col1.metric("Matching Patients", len(records))

    col2.metric(
        "Average Cholesterol",
        round(records["chol"].mean(), 2) if len(records) > 0 else 0
    )

    st.dataframe(
        records,
        use_container_width=True,
        hide_index=True
    )

    csv = records.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Patient Records",
        data=csv,
        file_name="heart_patient_records.csv",
        mime="text/csv"
    )
