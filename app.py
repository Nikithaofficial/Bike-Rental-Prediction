import joblib
import pandas as pd
import streamlit as st

model =joblib.load('./models/random_forest_model.pkl')


st.set_page_config(page_title="Bike Rental Prediction",page_icon="🚲",layout='wide')

st.title("🚲 Bike Rental Demand Predictor")
st.write(""" Predict the expected number of bike rentals for a given
    time, weather, and calendar condition using a Random Forest model.""")

st.divider()
st.subheader("📋 Enter Prediction Details")
st.markdown("### 🕐 Time Information")

col1,col2 =st.columns(2)

with col1: date =st.date_input("Date")
with col2: hour =st.slider("Hour",min_value=0,max_value=23,value=12)

st.markdown("### 🌤️ Weather Conditions")
col1,col2 =st.columns(2)
with col1: temp=st.number_input("Temperature (°C)", min_value=-0.0, max_value=45.0, value=20.0)
with col2: atemp=st.number_input("Feels-like Temperature (°C)", min_value=-0.0, max_value=50.0, value=20.0)
col1,col2 =st.columns(2)
with col1: humidity=st.slider("Humidity (%)", min_value=0, max_value=100, value=50)
with col2: windspeed=st.number_input("Windspeed (m/s)", min_value=0.0, max_value=70.0, value=10.0)

st.markdown("### 📅 Calendar Information")
col1,col2 =st.columns(2)
with col1:season =st.selectbox("Season",options=[1,2,3,4],format_func=lambda x:{1:"spring",2:"summer",3:"fall",4:"winter"}[x])
with col2:weather =st.selectbox("Weather",options=[1,2,3,4],format_func=lambda x:{1:"Clear",2:"Mist",3:"Light Snow/Rain",4:"Heavy Rain/Snow"}[x])
col1,col2 =st.columns(2)
with col1: holiday=st.selectbox("Holiday",options=[0,1],format_func=lambda x:{0:'No',1:'Yes'}[x])
with col2: workingday=st.selectbox("Working Day",options=[0,1],format_func=lambda x:{0:'No',1:'Yes'}[x])

st.divider()

if st.button("🚲 Predict Bike Rentals" , use_container_width=True):

     datetime=pd.Timestamp(year=date.year, month=date.month, day=date.day, hour=hour)
     year =datetime.year
     month =datetime.month
     day =datetime.day
     day_of_week =datetime.day_of_week

     input_data =pd.DataFrame({
        "season": [season],
        "holiday": [holiday],
        "workingday": [workingday],
        "weather": [weather],
        "temp": [temp],
        "atemp": [atemp],
        "humidity": [humidity],
        "windspeed": [windspeed],
        "year": [year],
        "month": [month],
        "day": [day],
        "hour": [hour],
        "day_of_week": [day_of_week]
     })
     prediction =model.predict(input_data)[0]
     print("Without [0]:", model.predict(input_data))
     prediction = max(0,prediction)

     st.divider()
     st.subheader("🎯 Prediction Result")

     col1 ,col2 ,col3 =st.columns(3)
     with col1: st.metric("🚲 Expected Rentals", f"{prediction:.0f}")
     with col2 :st.metric("🕐 Hour", f"{hour}")
     with col3 :st.metric("🌡️ Temperature", f"{temp:.1f} °C")


     st.success(f"Based on the conditions you entered, " 
                f"at {hour}:00 on {date}, the expected number of bike rentals is approximately {prediction:.0f}.")


st.divider()
st.subheader("🤖 Model Information")
col1 ,col2 ,col3 =st.columns(3)
with col1: st.metric("R² Score","0.888")
with col2 :st.metric( "MAE","46.75")
with col3 :st.metric( "RMSE","72.78")

st.caption("Model Performance Metrics: R² Score, Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE) are based on the validation dataset used during model training.")

st.subheader("📊 What Influences Bike Rentals?")

feature_importance =pd.Series(model.feature_importances_, index=[
        "season",
        "holiday",
        "workingday",
        "weather",
        "temp",
        "atemp",
        "humidity",
        "windspeed",
        "year",
        "month",
        "day",
        "hour",
        "day_of_week"
    ]).sort_values(ascending=True)

st.bar_chart(feature_importance, use_container_width=True)
st.caption("Feature Importance: The chart above shows the relative importance of each feature in predicting bike rentals. Features with higher values have a greater impact on the model's predictions.")

st.divider()

st.caption( "Bike Rental Demand Prediction • Machine Learning Portfolio Project")
