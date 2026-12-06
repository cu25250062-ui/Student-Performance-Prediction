
import streamlit as st
import pandas as pd
import joblib
import numpy as np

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


try:
    model, preprocessor = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# Extract feature information from preprocessor
if not hasattr(preprocessor, "feature_names_in_"):
    st.error("Preprocessor does not contain feature names.")
    st.stop()

feature_names = list(preprocessor.feature_names_in_)

# Find categorical encoder categories
categorical_options = {}

def find_encoder(transformer):
    if hasattr(transformer, "categories_"):
        return transformer

    if hasattr(transformer, "named_steps"):
        for step in transformer.named_steps.values():
            result = find_encoder(step)
            if result is not None:
                return result

    return None


for name, transformer, columns in preprocessor.transformers_:
    if name == "remainder" or columns is None:
        continue

    if isinstance(columns, slice):
        columns = feature_names[columns]
    elif isinstance(columns, str):
        columns = [columns]
    else:
        columns = list(columns)

    encoder = find_encoder(transformer)

    if encoder is not None:
        for col, categories in zip(columns, encoder.categories_):
            categorical_options[col] = [
                value for value in categories
                if not pd.isna(value)
            ]


# Website heading
st.title("🎓 Student Performance Prediction")
st.write(
    "Predict a student's final grade using Machine Learning."
)

st.divider()

st.subheader("Enter Student Details")

# Input form
with st.form("student_form"):

    input_values = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(feature_names):

        current_col = col1 if i % 2 == 0 else col2

        with current_col:

            if feature in categorical_options:
                options = categorical_options[feature]

                if len(options) > 0:
                    input_values[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        options
                    )
                else:
                    input_values[feature] = st.text_input(
                        feature.replace("_", " ").title()
                    )

            else:
                input_values[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    value=0.0,
                    step=1.0
                )

    submitted = st.form_submit_button(
        "Predict Student Performance",
        use_container_width=True
    )


# Prediction
if submitted:

    try:
        input_df = pd.DataFrame(
            [input_values],
            columns=feature_names
        )

        processed_data = preprocessor.transform(input_df)

        prediction = model.predict(processed_data)

        result = float(np.asarray(prediction).flatten()[0])

        st.divider()
        st.subheader("Prediction Result")

        st.success(
            f"Predicted Student Performance: {result:.2f}"
        )

        st.info(
            "Prediction generated successfully using the trained Machine Learning model."
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")


# Footer
st.divider()
st.caption("Student Performance Prediction | Machine Learning Project")

