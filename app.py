# ======================================
# Streamlit机器学习模型部署脚本
# 预测变量：age, potassium, time
# 结局变量：Diagnosis
# 模型文件：best_model.pkl
# ======================================

import streamlit as st
import pandas as pd
import joblib

# 页面设置
st.set_page_config(page_title="Diagnosis预测", layout="centered")

st.title("Diagnosis预测系统")
st.write("输入 age、potassium、time 后预测 Diagnosis")

# 加载模型（缓存防止重复加载）
@st.cache_resource
def load_model():
    return joblib.load("best_model.pkl")

model = load_model()

# 输入区
st.header("请输入预测指标")

age = st.number_input("Age", value=50.0)
potassium = st.number_input("Potassium", value=4.0)
time = st.number_input("Time", value=100.0)

# 预测按钮
if st.button("开始预测"):

    X = pd.DataFrame({
        "age": [age],
        "potassium": [potassium],
        "time": [time]
    })

    pred = model.predict(X)
    st.success(f"Diagnosis预测结果: {pred[0]}")

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)[0][1]
        st.info(f"预测概率: {prob:.4f}")
