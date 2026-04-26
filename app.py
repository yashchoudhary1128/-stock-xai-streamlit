import streamlit as st
import pandas as pd
import numpy as np
import shap
import lime
import lime.lime_tabular
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from IPython.display import HTML

st.title("📊 Stock Prediction + SHAP + LIME")

# Load data
df = pd.read_csv("https://raw.githubusercontent.com/plotly/datasets/master/finance-charts-apple.csv")
df = df[['Date','AAPL.Close']]
df.columns = ['date','close']

df['close'] = df['close'].astype(float)

# Prepare data
X = np.arange(len(df)).reshape(-1,1)
y = df['close']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

st.success("Model trained ✅")

# Prediction
input_value = st.number_input("Enter day index (e.g. 1000):", value=100)

prediction = model.predict([[input_value]])
st.write(f"📈 Predicted Price: {prediction[0]:.2f}")

# ------------------ LIME ------------------
st.subheader("🔍 LIME Explanation")

explainer = lime.lime_tabular.LimeTabularExplainer(
    X_train,
    mode='regression'
)

exp = explainer.explain_instance(np.array([input_value]), model.predict)

lime_html = exp.as_html()

# Fix dark mode text
lime_html = lime_html.replace("color: black;", "color: white;")
lime_html = lime_html.replace("background-color: white;", "background-color: #0E1117;")

st.components.v1.html(lime_html, height=400)
st.markdown("""
<style>
body {
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ------------------ SHAP ------------------
st.subheader("📊 SHAP Explanation")

explainer_shap = shap.Explainer(model.predict, X_train[:50])
shap_values = explainer_shap(X_test[:10])

fig, ax = plt.subplots()
shap.plots.bar(shap_values, show=False)
st.pyplot(fig)