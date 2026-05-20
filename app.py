import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

st.title("Calories Burned Predictor")
st.write("Upload files → Train → Predict")

# File upload
calories_file = st.file_uploader("Upload calories.csv", type="csv")
exercise_file = st.file_uploader("Upload exercise.csv", type="csv")

if calories_file and exercise_file:
    # Load data
    calories = pd.read_csv(calories_file)
    exercise = pd.read_csv(exercise_file)
    data = exercise.merge(calories, on="User_ID")
    data.replace({"Gender":{"male":0,"female":1}}, inplace=True)

    # Train model
    X = data[['Gender','Age','Height','Weight','Duration','Heart_Rate','Body_Temp']]
    y = data['Calories']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    # Show accuracy
    y_pred = model.predict(scaler.transform(X_test))
    st.write(f"R² Score: {r2_score(y_test, y_pred):.3f}")
    st.write(f"MAE: {mean_absolute_error(y_test, y_pred):.1f} kcal")

    st.divider()
    st.header("Predict Calories")

    # Input fields
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", 10, 80, 25)
    height = st.number_input("Height (cm)", 100.0, 220.0, 170.0)
    weight = st.number_input("Weight (kg)", 30.0, 150.0, 65.0)
    duration = st.number_input("Duration (min)", 1.0, 180.0, 30.0)
    heart_rate = st.number_input("Heart Rate", 60, 200, 110)
    body_temp = st.number_input("Body Temp (°C)", 35.0, 42.0, 38.0)

    if st.button("Predict"):
        gender_num = 0 if gender == "Male" else 1
        user_data = np.array([[gender_num, age, height, weight, duration, heart_rate, body_temp]])
        result = model.predict(scaler.transform(user_data))
        st.success(f"Estimated Calories: {result[0]:.2f} kcal")
else:
    st.info("Upload both CSV files to start")
