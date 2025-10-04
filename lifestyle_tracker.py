import streamlit as st
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ---------- Page Config ----------
st.set_page_config(page_title="Advanced Sleep & Lifestyle Tracker", layout="wide")
st.markdown("<h1 style='text-align:center;'>🛌 Sleep & Lifestyle Tracker</h1>", unsafe_allow_html=True)

# ---------- Load Dataset ----------
data = pd.read_csv("dataset/student_lifestyle_dataset.csv")  # your uploaded dataset

# ---------- Data Preprocessing ----------
data['Sleep_Quality_Num'] = data['Sleep_Quality'].map({'Poor': 0, 'Good': 1, 'Excellent': 2})
data['Nutrition_Num'] = data['Nutrition'].map({'Unhealthy': 0, 'Balanced': 1})

X = data[['Sleep_Hours','Sleep_Quality_Num','Exercise_Days','Nutrition_Num','Screen_Time']]
y = data['Risk_Level']

# ---------- Train Model ----------
model = DecisionTreeClassifier()
model.fit(X, y)

# ---------- Ask User Questions ----------
st.subheader("Enter Your Lifestyle Details")
col1, col2 = st.columns(2)

with col1:
    sleep_hours = st.slider("🛏 Sleep Duration (hours/night)", 0, 12, 7)
    sleep_quality = st.selectbox("💤 Sleep Quality", ["Poor", "Good", "Excellent"])
    exercise_days = st.slider("🏋️ Exercise Frequency (days/week)", 0, 7, 3)

with col2:
    nutrition_quality = st.selectbox("🥗 Nutrition Quality", ["Unhealthy", "Balanced"])
    screen_time = st.slider("📱 Screen Time (hours/day)", 0, 12, 4)

# ---------- Convert Inputs to Numeric ----------
sleep_quality_num = {'Poor':0, 'Good':1, 'Excellent':2}[sleep_quality]
nutrition_num = {'Unhealthy':0, 'Balanced':1}[nutrition_quality]
user_features = [[sleep_hours, sleep_quality_num, exercise_days, nutrition_num, screen_time]]

# ---------- Predict Risk ----------
predicted_risk = model.predict(user_features)[0]

# ---------- Generate Recommendations ----------
def generate_recommendations(risk, sleep_hours, sleep_quality, exercise_days, nutrition_quality, screen_time):
    recs = []
    if sleep_hours < 7:
        recs.append("🛌 Try to sleep at least 7 hours.")
    if sleep_quality == "Poor":
        recs.append("💤 Improve sleep quality by avoiding screens before bed.")
    if exercise_days < 3:
        recs.append("🏋️ Exercise at least 3 days per week.")
    if nutrition_quality == "Unhealthy":
        recs.append("🥗 Eat a balanced diet.")
    if screen_time > 6:
        recs.append("📱 Reduce screen time for better health.")
    if risk == "Low" and not recs:
        recs.append("🎉 Excellent! Keep maintaining your healthy lifestyle.")
    return recs

recommendations = generate_recommendations(predicted_risk, sleep_hours, sleep_quality, exercise_days, nutrition_quality, screen_time)

# ---------- Display Risk ----------
st.subheader("💡 Predicted Lifestyle Risk")
risk_color = {"Low": "green", "Moderate": "orange", "High": "red"}
st.markdown(f"<h2 style='color:{risk_color[predicted_risk]}'>{predicted_risk}</h2>", unsafe_allow_html=True)

# ---------- Compact Radar Chart ----------
st.subheader("📊 Lifestyle Components Radar Chart")
labels = np.array(["Sleep Hours","Sleep Quality","Exercise Days","Nutrition","Screen Time"])
values = np.array([
    sleep_hours/12*10,
    sleep_quality_num/2*10,
    exercise_days/7*10,
    nutrition_num*10,
    (12-screen_time)/12*10
])
values = np.append(values, values[0])
angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False)
angles = np.append(angles, angles[0])

chart_col, _ = st.columns([1,3])
with chart_col:
    fig = plt.figure(figsize=(2,2), dpi=80)
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles, values, 'o-', linewidth=2, color='#1f77b4')
    ax.fill(angles, values, alpha=0.25, color='#1f77b4')
    ax.set_thetagrids(angles[:-1]*180/np.pi, labels, fontsize=6)
    ax.set_ylim(0,10)
    ax.set_xticks([])
    ax.set_yticks([2,4,6,8,10])
    fig.tight_layout()
    st.pyplot(fig, bbox_inches='tight')

# ---------- Display Recommendations ----------
st.subheader("✅ Personalized Recommendations")
for r in recommendations:
    st.write("- " + r)
