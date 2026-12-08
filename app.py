import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm
from datetime import datetime

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide"
)

FEATURES = [
    "age", "studytime", "failures", "schoolsup", "famsup",
    "internet", "absences", "G1", "G2"
]

@st.cache_resource
def load_model():
    return joblib.load("student_performance_model.pkl")

@st.cache_data
def load_data():
    try:
        return pd.read_csv("student_data.csv")
    except Exception:
        return None

try:
    model = load_model()
except Exception as error:
    st.error(f"Model could not be loaded: {error}")
    st.stop()

data = load_data()

st.title("🎓 Student Performance Prediction")
st.caption("An interactive machine-learning dashboard to estimate a student's final grade.")
st.divider()

with st.sidebar:
    st.header("About this project")
    st.write("This app uses a Random Forest model trained on selected student details.")
    st.info("The predicted grade is an estimate, not a guarantee of a student's actual result.")
    st.caption("Target: G3 (final grade, 0–20)")

tab_predict, tab_analytics = st.tabs(["🧑‍🎓 Predict Performance", "📊 Dataset Analytics"])

with tab_predict:
    st.subheader("Enter student details")
    st.write("Only nine easy-to-understand inputs are required.")

    with st.form("student_input_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.slider("Age", 15, 22, 17)
            study_labels = {
                "Less than 2 hours/week": 1,
                "2 to 5 hours/week": 2,
                "5 to 10 hours/week": 3,
                "More than 10 hours/week": 4
            }
            study_label = st.selectbox("Study time", list(study_labels.keys()), index=1)
            failures = st.selectbox("Previous class failures", [0, 1, 2, 3], index=0)

        with c2:
            absences = st.number_input("Number of absences", min_value=0, max_value=100, value=4, step=1)
            g1 = st.slider("First period grade (G1)", 0, 20, 10)
            g2 = st.slider("Second period grade (G2)", 0, 20, 10)

        with c3:
            schoolsup = st.selectbox("Extra school support?", ["yes", "no"], index=1)
            famsup = st.selectbox("Family study support?", ["yes", "no"], index=0)
            internet = st.selectbox("Internet access at home?", ["yes", "no"], index=0)

        submitted = st.form_submit_button("Predict Final Grade", use_container_width=True, type="primary")

    if submitted:
        student = pd.DataFrame([{
            "age": age,
            "studytime": study_labels[study_label],
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "internet": internet,
            "absences": absences,
            "G1": g1,
            "G2": g2
        }], columns=FEATURES)

        score = float(model.predict(student)[0])
        score = max(0.0, min(20.0, score))

        if score < 10:
            category = "Needs improvement"
        elif score < 14:
            category = "Average"
        elif score < 17:
            category = "Good"
        else:
            category = "Excellent"

        st.divider()
        st.subheader("Prediction result")
        m1, m2 = st.columns(2)
        m1.metric("Estimated final grade (G3)", f"{score:.1f} / 20")
        m2.metric("Performance category", category)
        st.progress(int(round(score / 20 * 100)))
        st.caption("Performance labels are simple project categories, not official school grading boundaries.")

        st.markdown("### What-if analysis")
        st.write("Try changing study time or absences to see how the model's estimate changes.")
        w1, w2 = st.columns(2)
        with w1:
            new_study_label = st.selectbox(
                "What if study time changes?",
                list(study_labels.keys()),
                index=list(study_labels.keys()).index(study_label),
                key="whatif_study"
            )
        with w2:
            new_absences = st.slider(
                "What if absences change?",
                0, 100, int(absences), key="whatif_absences"
            )

        scenario = student.copy()
        scenario.loc[0, "studytime"] = study_labels[new_study_label]
        scenario.loc[0, "absences"] = new_absences
        scenario_score = float(model.predict(scenario)[0])
        scenario_score = max(0.0, min(20.0, scenario_score))
        delta = scenario_score - score
        st.metric("What-if estimated grade", f"{scenario_score:.1f} / 20", f"{delta:+.1f} marks vs original")

        st.caption("What-if results show model estimates only. They do not prove that changing one factor will cause a particular grade change.")

        def make_pdf():
            buffer = BytesIO()
            pdf = canvas.Canvas(buffer, pagesize=A4)
            width, height = A4
            y_pos = height - 2.5 * cm
            pdf.setFont("Helvetica-Bold", 18)
            pdf.drawString(2 * cm, y_pos, "Student Performance Prediction Report")
            y_pos -= 1.2 * cm
            pdf.setFont("Helvetica", 10)
            pdf.drawString(2 * cm, y_pos, f"Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}")
            y_pos -= 1.0 * cm
            pdf.setFont("Helvetica-Bold", 13)
            pdf.drawString(2 * cm, y_pos, f"Estimated final grade: {score:.1f} / 20")
            y_pos -= 0.7 * cm
            pdf.drawString(2 * cm, y_pos, f"Performance category: {category}")
            y_pos -= 1.0 * cm
            pdf.setFont("Helvetica-Bold", 11)
            pdf.drawString(2 * cm, y_pos, "Student inputs")
            y_pos -= 0.6 * cm
            pdf.setFont("Helvetica", 10)
            readable = [
                ("Age", age),
                ("Study time", study_label),
                ("Previous failures", failures),
                ("School support", schoolsup),
                ("Family support", famsup),
                ("Internet at home", internet),
                ("Absences", absences),
                ("First period grade (G1)", g1),
                ("Second period grade (G2)", g2)
            ]
            for label, value in readable:
                pdf.drawString(2.2 * cm, y_pos, f"{label}: {value}")
                y_pos -= 0.5 * cm
            y_pos -= 0.4 * cm
            pdf.setFont("Helvetica-Oblique", 9)
            pdf.drawString(2 * cm, y_pos, "Note: This is an ML-based estimate, not an official academic result.")
            pdf.save()
            buffer.seek(0)
            return buffer.getvalue()

        st.download_button(
            "⬇️ Download PDF Report",
            data=make_pdf(),
            file_name="student_performance_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

with tab_analytics:
    st.subheader("Explore the student dataset")
    if data is None:
        st.warning("Add student_data.csv to the same GitHub repository as app.py to enable dataset charts.")
    else:
        a1, a2, a3 = st.columns(3)
        a1.metric("Students in dataset", len(data))
        a2.metric("Average final grade", f"{data['G3'].mean():.1f} / 20")
        a3.metric("Average absences", f"{data['absences'].mean():.1f}")

        chart1, chart2 = st.columns(2)
        with chart1:
            fig_grade = px.histogram(
                data, x="G3", nbins=15,
                title="Distribution of final grades (G3)",
                labels={"G3": "Final grade", "count": "Number of students"}
            )
            st.plotly_chart(fig_grade, use_container_width=True)
        with chart2:
            study_summary = data.groupby("studytime", as_index=False)["G3"].mean()
            study_summary["Study time category"] = study_summary["studytime"].map({
                1: "Under 2 hours", 2: "2–5 hours", 3: "5–10 hours", 4: "Over 10 hours"
            })
            fig_study = px.bar(
                study_summary, x="Study time category", y="G3",
                title="Average final grade by study-time category",
                labels={"G3": "Average final grade", "Study time category": "Study time"}
            )
            st.plotly_chart(fig_study, use_container_width=True)

        fig_abs = px.scatter(
            data, x="absences", y="G3",
            title="Absences vs final grade",
            labels={"absences": "Number of absences", "G3": "Final grade"}
        )
        st.plotly_chart(fig_abs, use_container_width=True)

st.divider()
st.caption("Student Performance Prediction | Machine Learning Project")
