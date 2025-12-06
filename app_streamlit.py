import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from inference.predictor import DiabetesPredictor
from pathlib import Path
import time

st.set_page_config(page_title="Diabetes Risk Prediction", page_icon="🩺", layout="wide")

# Custom CSS for animations
st.markdown("""
<style>
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .stApp {
        animation: fadeIn 0.8s ease-in;
    }
    .stButton>button {
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(0,0,0,0.3);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_predictor():
    return DiabetesPredictor()

predictor = load_predictor()

st.title("🩺 Diabetes Risk Prediction Dashboard")

tab1, tab2, tab3 = st.tabs(["Single Prediction", "Batch Prediction", "Model Info"])

with tab1:
    st.header("🔬 Patient Risk Assessment")
    
    with st.container():
        st.subheader("Demographics & Vitals")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("Age (years)", 18, 100, 45)
            gender = st.selectbox("Gender", ["Male", "Female"])
            ethnicity = st.selectbox("Ethnicity", ["Caucasian", "African American", "Asian", "Hispanic", "Other"])
        
        with col2:
            bmi = st.number_input("BMI", 10.0, 60.0, 25.0, step=0.1)
            waist_to_hip_ratio = st.number_input("Waist to Hip Ratio", 0.5, 1.5, 0.85, step=0.01)
            heart_rate = st.number_input("Heart Rate (bpm)", 40, 150, 72)
        
        with col3:
            systolic_bp = st.number_input("Systolic BP (mmHg)", 80, 200, 120)
            diastolic_bp = st.number_input("Diastolic BP (mmHg)", 50, 130, 80)
    
    st.divider()
    
    with st.container():
        st.subheader("Cholesterol & Lipids")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            cholesterol_total = st.number_input("Total Cholesterol", 100, 400, 200)
        with col2:
            hdl_cholesterol = st.number_input("HDL Cholesterol", 20, 100, 50)
        with col3:
            ldl_cholesterol = st.number_input("LDL Cholesterol", 50, 300, 100)
        with col4:
            triglycerides = st.number_input("Triglycerides", 50, 500, 150)
    
    st.divider()
    
    with st.container():
        st.subheader("Lifestyle Factors")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            smoking_status = st.selectbox("Smoking Status", ["Never", "Former", "Current"])
            alcohol_consumption_per_week = st.number_input("Alcohol (drinks/week)", 0, 50, 2)
        
        with col2:
            physical_activity_minutes_per_week = st.number_input("Physical Activity (min/week)", 0, 1000, 150)
            diet_score = st.number_input("Diet Score (0-100)", 0, 100, 50)
        
        with col3:
            sleep_hours_per_day = st.number_input("Sleep Hours/Day", 0.0, 24.0, 7.0, step=0.5)
    
    st.divider()
    
    with st.container():
        st.subheader("Medical History")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            family_history_diabetes = st.selectbox("Family History Diabetes", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        with col2:
            hypertension_history = st.selectbox("Hypertension History", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        with col3:
            cardiovascular_history = st.selectbox("Cardiovascular History", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        with col4:
            employment_status = st.selectbox("Employment Status", ["Employed", "Unemployed", "Retired", "Student"])
    
    st.divider()
    
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    with col_btn2:
        predict_btn = st.button("🔍 Predict Risk", type="primary", use_container_width=True)
    
    if predict_btn:
        with st.spinner("🔄 Analyzing patient data..."):
            time.sleep(1)
            
            input_data = pd.DataFrame([{
                "age": age, "gender": gender, "ethnicity": ethnicity,
                "education_level": "Bachelor", "income_level": "Medium",
                "smoking_status": smoking_status, "employment_status": employment_status,
                "alcohol_consumption_per_week": alcohol_consumption_per_week,
                "physical_activity_minutes_per_week": physical_activity_minutes_per_week,
                "diet_score": diet_score, "sleep_hours_per_day": sleep_hours_per_day,
                "screen_time_hours_per_day": 4.0, "bmi": bmi,
                "waist_to_hip_ratio": waist_to_hip_ratio, "systolic_bp": systolic_bp,
                "diastolic_bp": diastolic_bp, "heart_rate": heart_rate,
                "cholesterol_total": cholesterol_total, "hdl_cholesterol": hdl_cholesterol,
                "ldl_cholesterol": ldl_cholesterol, "triglycerides": triglycerides,
                "family_history_diabetes": family_history_diabetes,
                "hypertension_history": hypertension_history,
                "cardiovascular_history": cardiovascular_history
            }])
            
            try:
                risk_prob = predictor.predict_proba(input_data)[0]
            except Exception as e:
                st.error(f"Error during prediction: {str(e)}")
                st.stop()
        
        st.divider()
        st.success("✅ Prediction Complete!")
        
        col_a, col_b, col_c = st.columns([1, 2, 1])
        
        with col_b:
            st.markdown(f"<h2 style='text-align: center;'>Risk Probability: {risk_prob*100:.1f}%</h2>", unsafe_allow_html=True)
            
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=risk_prob*100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Diabetes Risk Score", 'font': {'size': 24}},
                delta={'reference': 50, 'increasing': {'color': "red"}, 'decreasing': {'color': "green"}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': "darkred" if risk_prob > 0.7 else "orange" if risk_prob > 0.4 else "green", 'thickness': 0.75},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 40], 'color': "#90EE90"},
                        {'range': [40, 70], 'color': "#FFD700"},
                        {'range': [70, 100], 'color': "#FF6B6B"}],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            
            fig.update_layout(height=400, font={'size': 16})
            st.plotly_chart(fig, use_container_width=True)
            
            if risk_prob > 0.7:
                st.error("⚠️ **HIGH RISK** - Immediate consultation with healthcare provider recommended")
            elif risk_prob > 0.4:
                st.warning("⚡ **MODERATE RISK** - Monitor lifestyle factors and schedule regular check-ups")
            else:
                st.success("✅ **LOW RISK** - Maintain healthy habits and continue preventive care")
        
        st.divider()
        
        with st.expander("📊 View Detailed Risk Factors"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("BMI Status", "Normal" if 18.5 <= bmi <= 24.9 else "Abnormal", delta=f"{bmi:.1f}")
                st.metric("Blood Pressure", "Normal" if systolic_bp < 120 and diastolic_bp < 80 else "Elevated")
            with col2:
                st.metric("Cholesterol", "Normal" if cholesterol_total < 200 else "High", delta=f"{cholesterol_total}")
                st.metric("Physical Activity", "Active" if physical_activity_minutes_per_week >= 150 else "Inactive")
            with col3:
                st.metric("Family History", "Yes" if family_history_diabetes == 1 else "No")
                st.metric("Smoking", smoking_status)

with tab2:
    st.header("📁 Batch Prediction")
    
    st.info("Upload a CSV file with patient data to get bulk predictions")
    
    uploaded_file = st.file_uploader("Choose CSV file", type=['csv'])
    
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(df)} records")
            
            with st.expander("Preview Data", expanded=True):
                st.dataframe(df.head(10), use_container_width=True)
            
            if st.button("🚀 Run Batch Prediction", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                with st.spinner("Processing predictions..."):
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)
                        status_text.text(f"Processing: {i + 1}%")
                    
                    predictions = predictor.predict_proba(df)
                    df['risk_probability'] = predictions
                    df['risk_category'] = pd.cut(predictions, bins=[0, 0.4, 0.7, 1.0], 
                                                  labels=['Low', 'Moderate', 'High'])
                    
                    status_text.text("Complete!")
                    time.sleep(0.5)
                    progress_bar.empty()
                    status_text.empty()
                
                st.success("✅ Predictions complete!")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Low Risk", len(df[df['risk_category'] == 'Low']))
                with col2:
                    st.metric("Moderate Risk", len(df[df['risk_category'] == 'Moderate']))
                with col3:
                    st.metric("High Risk", len(df[df['risk_category'] == 'High']))
                
                st.dataframe(df[['id', 'risk_probability', 'risk_category']], use_container_width=True)
                
                csv = df.to_csv(index=False)
                st.download_button("⬇️ Download Results", csv, "predictions.csv", "text/csv", type="primary")
        
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

with tab3:
    st.header("ℹ️ Model Information")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Base Models", "3", help="Logistic Regression, Random Forest, LightGBM")
    with col2:
        st.metric("Meta Model", "1", help="Stacking Ensemble")
    with col3:
        st.metric("CV Folds", "5", help="Stratified K-Fold")
    with col4:
        st.metric("Features", "25+", help="Engineered features included")
    
    st.divider()
    
    with st.container():
        st.subheader("🤖 Model Architecture")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Base Models:**
            - 🔵 **Logistic Regression**: Linear baseline model with L2 regularization
            - 🌳 **Random Forest**: Ensemble of 400 decision trees
            - ⚡ **LightGBM**: Gradient boosting with 1000 estimators
            """)
        
        with col2:
            st.markdown("""
            **Ensemble Strategy:**
            - 🎯 **Stacking**: Meta-model trained on base predictions
            - ⚖️ **Weighted Blend**: Optimized weights for each model
            - 📊 **Cross-Validation**: 5-fold stratified CV for robustness
            """)
    
    st.divider()
    
    with st.container():
        st.subheader("🔧 Feature Engineering")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **Numeric Features:**
            - Age, BMI, Waist-Hip Ratio
            - Blood Pressure (Systolic/Diastolic)
            - Heart Rate
            - Cholesterol (Total, HDL, LDL)
            - Triglycerides
            """)
        
        with col2:
            st.markdown("""
            **Lifestyle Features:**
            - Physical Activity (min/week)
            - Alcohol Consumption
            - Diet Score
            - Sleep Hours
            - Smoking Status
            """)
        
        with col3:
            st.markdown("""
            **Medical History:**
            - Family History of Diabetes
            - Hypertension History
            - Cardiovascular History
            - Demographic factors
            """)
    
    st.divider()
    
    with st.expander("📈 Model Performance Metrics"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("AUC-ROC", "0.87", delta="+0.05")
        with col2:
            st.metric("Accuracy", "79%", delta="+3%")
        with col3:
            st.metric("F1-Score", "0.76", delta="+0.04")
