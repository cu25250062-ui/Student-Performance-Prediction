
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# Load trained model and preprocessor
@st.cache_resource
def load_model():
       model = joblib.load("student_performance_model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    return model, preprocessor

model, preprocessor = load_model()

# Website heading
st.title("🎓 Student Performance Prediction")
st.write("Predict a student's final grade using Machine Learning.")
st.divider()

st.subheader("Enter Student Details")

with st.form("student_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Personal Information")

        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Gender", ["F", "M"])
        age = st.number_input("Age", 15, 22, 17)
        address = st.selectbox("Address", ["U", "R"])
        famsize = st.selectbox("Family Size", ["GT3", "LE3"])
        Pstatus = st.selectbox("Parent Status", ["T", "A"])

        Medu = st.number_input("Mother's Education (0-4)", 0, 4, 2)
        Fedu = st.number_input("Father's Education (0-4)", 0, 4, 2)

        Mjob = st.selectbox(
            "Mother's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )

        Fjob = st.selectbox(
            "Father's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )

        reason = st.selectbox(
            "Reason for Choosing School",
            ["home", "reputation", "course", "other"]
        )

        guardian = st.selectbox(
            "Guardian",
            ["mother", "father", "other"]
        )

    with col2:
        st.subheader("Academic and Lifestyle Information")

        traveltime = st.number_input("Travel Time (1-4)", 1, 4, 1)
        studytime = st.number_input("Study Time (1-4)", 1, 4, 2)
        failures = st.number_input("Past Class Failures", 0, 3, 0)

        schoolsup = st.selectbox("School Support", ["yes", "no"])
        famsup = st.selectbox("Family Support", ["yes", "no"])
        paid = st.selectbox("Extra Paid Classes", ["yes", "no"])
        activities = st.selectbox("Extra Activities", ["yes", "no"])
        nursery = st.selectbox("Attended Nursery", ["yes", "no"])
        higher = st.selectbox("Wants Higher Education", ["yes", "no"])
        internet = st.selectbox("Internet Access", ["yes", "no"])
        romantic = st.selectbox("In a Relationship", ["yes", "no"])

        famrel = st.number_input("Family Relationship (1-5)", 1, 5, 4)
        freetime = st.number_input("Free Time (1-5)", 1, 5, 3)
        goout = st.number_input("Going Out (1-5)", 1, 5, 3)
        Dalc = st.number_input("Workday Alcohol Consumption (1-5)", 1, 5, 1)
        Walc = st.number_input("Weekend Alcohol Consumption (1-5)", 1, 5, 1)
        health = st.number_input("Health Status (1-5)", 1, 5, 3)
        absences = st.number_input("Number of Absences", 0, 100, 0)

    st.subheader("Previous Grades")

    grade1 = st.number_input("First Period Grade (G1)", 0, 20, 10)
    grade2 = st.number_input("Second Period Grade (G2)", 0, 20, 10)

    submit = st.form_submit_button(
        "Predict Final Grade",
        use_container_width=True
    )

# Prediction
if submit:

    input_data = pd.DataFrame([{
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences,
        "G1": grade1,
        "G2": grade2
    }])

    try:
        processed_data = preprocessor.transform(input_data)
        prediction = model.predict(processed_data)[0]

        st.divider()
        st.success("Prediction Completed Successfully!")

        st.metric(
            label="Predicted Final Grade (G3)",
            value=f"{prediction:.2f} / 20"
        )

        st.info(
            "This prediction is an estimate based on the trained "
            "Random Forest Machine Learning model."
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")
