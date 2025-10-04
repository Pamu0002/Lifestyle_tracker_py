import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# -----------------------------
# 🎨 Page Config
# -----------------------------
st.set_page_config(page_title="Student Stress Analyzer", page_icon="📊", layout="wide")

# Custom CSS for nicer UI
st.markdown("""
    <style>
        .main {
            background-color: #f8f9fa;
            padding: 20px;
        }
        .stProgress > div > div > div > div {
            background-color: #ff6f61;
        }
        h1, h2, h3 {
            color: #333333;
            font-family: "Segoe UI", sans-serif;
        }
    </style>
""", unsafe_allow_html=True)

st.title("📊 Student Stress Analyzer")
st.write("An interactive AI tool that predicts and visualizes student stress levels and provides a personalized work plan.")

# -----------------------------
# 📂 Load Datasets
# -----------------------------
try:
    data = pd.read_csv("dataset/stress_dataset.csv")
except FileNotFoundError:
    st.error("Dataset not found! Please upload `stress_dataset.csv` in the `dataset` folder.")
    st.stop()

try:
    plan_data = pd.read_csv("dataset/stress_plans.csv", quotechar='"')
except FileNotFoundError:
    st.warning("Work Plan dataset not found! Using default plans.")
    plan_data = pd.DataFrame({
        "stress_level":["High","Moderate","Low"],
        "recommended_action":["Take a break","Short walk","Hobby time"],
        "description":["Relax and meditate 10 min","15 min walk outside","Engage in a favorite hobby"],
        "duration_hours":[0.17,0.25,1],
        "priority":["High","Medium","Low"],
        "notes":["Morning","Afternoon","Evening"]
    })

# Map priority to numeric for sorting
priority_map = {"High":3, "Medium":2, "Low":1}
plan_data["priority_value"] = plan_data["priority"].map(priority_map)

# -----------------------------
# 🏠 Sidebar - User Input
# -----------------------------
st.sidebar.header("🔧 Input Parameters")
study_time = st.sidebar.slider("Study Time (hours/day)", 1, 12, 2)
failures = st.sidebar.slider("Number of Failures", 0, 10, 0)
absences = st.sidebar.slider("Number of Absences", 0, 50, 5)
emotion_confidence = st.sidebar.slider("Emotion Confidence (0-1)", 0.0, 1.0, 0.5)
emotional_stability = st.sidebar.slider("Emotional Stability (0-1)", 0.0, 1.0, 0.5)

# -----------------------------
# 🚀 Train Model
# -----------------------------
X = data[["study_time", "failures", "absences", "emotion_confidence", "emotional_stability"]]
y = data["stress_score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# 🔍 Prediction & Personalized Plan
# -----------------------------
def format_duration(hours):
    return f"{int(hours*60)} min" if hours < 1 else f"{hours} hrs"

if st.sidebar.button("🔍 Analyze Stress Level"):
    input_data = [[study_time, failures, absences, emotion_confidence, emotional_stability]]
    predicted_score = model.predict(input_data)[0]
    stress_score = round(predicted_score, 2)

    # Stress level classification
    if stress_score >= 70:
        stress_level_text = "🔴 High Stress"
        stress_level = "High"
    elif stress_score >= 40:
        stress_level_text = "🟡 Moderate Stress"
        stress_level = "Moderate"
    else:
        stress_level_text = "🟢 Low Stress"
        stress_level = "Low"

    # Display results
    st.subheader(f"Stress Level: {stress_level_text}")
    st.progress(stress_score / 100)
    st.metric(label="Stress Score", value=f"{stress_score}%")
    
    # Generate personalized plan
    st.subheader("📝 Personalized Work / Study Plan")
    recommended_plan = plan_data[plan_data["stress_level"] == stress_level].sort_values(by="priority_value", ascending=False)
    color_map = {"High":"#ff4d4d", "Medium":"#ffa500", "Low":"#32cd32"}
    
    for idx, row in recommended_plan.iterrows():
        st.markdown(f"<span style='color:{color_map[row['priority']]}'><b>🔹 {row['recommended_action']}</b></span>", unsafe_allow_html=True)
        st.write(f"{row['description']} | Duration: {format_duration(row['duration_hours'])} | Notes: {row['notes']}")

    # Download button
    st.download_button(
        label="💾 Download My Plan",
        data=recommended_plan.drop(columns="priority_value").to_csv(index=False),
        file_name=f"{stress_level}_stress_plan.csv",
        mime="text/csv"
    )

# -----------------------------
# 📊 Visualization Section
# -----------------------------
st.subheader("📈 Stress Dataset Insights")
col1, col2 = st.columns(2)

# Histogram of stress scores
with col1:
    fig1, ax1 = plt.subplots()
    sns.histplot(data["stress_score"], bins=20, kde=True, color="#4a90e2", ax=ax1)
    ax1.set_title("Distribution of Stress Scores")
    ax1.set_xlabel("Stress Score")
    ax1.set_ylabel("Frequency")
    st.pyplot(fig1)

# Study time vs stress scatter plot
with col2:
    fig2, ax2 = plt.subplots()
    ax2.scatter(data["study_time"], data["stress_score"], alpha=0.7, color="#ff6f61")
    ax2.set_title("Study Time vs Stress Score")
    ax2.set_xlabel("Study Time (hours/day)")
    ax2.set_ylabel("Stress Score")
    st.pyplot(fig2)

# Show dataset sample
with st.expander("📂 View Training Dataset"):
    st.dataframe(data.head())
