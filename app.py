import streamlit as st
import joblib
import numpy as np

# Load the trained model
model = joblib.load('sgpa_prediction_random_forest_model.pkl')

st.set_page_config(page_title="SGPA Prediction App", layout="centered")
st.title('Predict Student SGPA')

st.markdown("Enter the student's academic and behavioral details to predict their Semester Grade Point Average (SGPA).")

# Input fields for features
st.sidebar.header('Student Input Features')
def user_input_features():
    previous_cgpa = st.sidebar.slider('Previous CGPA', 5.0, 10.0, 7.5)
    study_hours_per_day = st.sidebar.slider('Study Hours Per Day', 1, 8, 4)
    attendance_percentage = st.sidebar.slider('Attendance Percentage', 50, 100, 75)
    internal_marks = st.sidebar.slider('Internal Marks', 40, 100, 70)
    assignments_completed_percentage = st.sidebar.slider('Assignments Completed Percentage', 40, 100, 70)
    practical_marks = st.sidebar.slider('Practical Marks', 40, 100, 70)
    backlogs = st.sidebar.slider('Backlogs', 0, 4, 1)
    mock_test_score = st.sidebar.slider('Mock Test Score', 35, 100, 65)
    sleep_hours = st.sidebar.slider('Sleep Hours', 4.5, 9.0, 7.0)
    mobile_usage_hours = st.sidebar.slider('Mobile Usage Hours', 0.5, 8.0, 4.0)

    data = {
        'Previous_CGPA': previous_cgpa,
        'Study_Hours_Per_Day': study_hours_per_day,
        'Attendance_Percentage': attendance_percentage,
        'Internal_Marks': internal_marks,
        'Assignments_Completed_Percentage': assignments_completed_percentage,
        'Practical_Marks': practical_marks,
        'Backlogs': backlogs,
        'Mock_Test_Score': mock_test_score,
        'Sleep_Hours': sleep_hours,
        'Mobile_Usage_Hours': mobile_usage_hours
    }
    features = np.array(list(data.values())).reshape(1, -1)
    return features

input_df = user_input_features()

st.subheader('Predicted SGPA')

if st.button('Predict'):
    prediction = model.predict(input_df)[0]
    st.success(f"The predicted SGPA is: {prediction:.2f}")

st.markdown("""
--- 
**How to deploy this app:**
1. Download `sgpa_prediction_random_forest_model.pkl` and `app.py` from your Colab files.
2. Create a `requirements.txt` file with `streamlit`, `scikit-learn`, `numpy`, and `joblib`.
3. Run `streamlit run app.py` in your terminal where these files are located.
""")
