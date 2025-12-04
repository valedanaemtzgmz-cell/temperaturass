import numpy as np
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression   # ← FALTABA ESTO

st.write('''
# Predicción de Temperatura en Ciudades de México
''')

st.image("clima.png", caption="Predicción de temperatura por ciudad, año y mes.")

st.header("Datos para la predicción")

city = st.selectbox("Ciudad:", ["Acapulco", "Acuña", "Aguascalientes"])
year = st.number_input("Año:", min_value=1800, max_value=2100, value=2020, step=1)
month = st.number_input("Mes (1-12):", min_value=1, max_value=12, value=1, step=1)

city_map = {"Acapulco": 0, "Acuña": 1, "Aguascalientes": 2}
city_value = city_map[city]

df_user = pd.DataFrame({
    "City": [city_value],
    "Year": [year],
    "Month": [month]
})

df = pd.read_csv("MexicoTemperaturesClean.csv")

df["City"] = df["City"].astype("category").cat.codes

X = df[["City", "Year", "Month"]]
y = df["Temperature"]

modelo = LinearRegression()
modelo.fit(X, y)

prediccion = modelo.predict(df_user)[0]

st.subheader("Temperatura esperada:")
st.write(f" **{prediccion:.2f} °C**")

with st.expander("Ver datos ingresados"):
    st.write(df_user)
