"""Titanic 生存預測 Streamlit 應用程式。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


DATA_FILE = Path(__file__).resolve().parent / "titanic_clean.csv"
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]

st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢")
st.title("🚢 Titanic 生存預測6666")
st.write("輸入乘客資料，使用隨機森林模型預測生存結果。")

if not DATA_FILE.exists():
    st.error("找不到 titanic_clean.csv。請先在終端機執行：python prepare_data.py")
    st.stop()

# 讀取第一階段清理後的 CSV，並以其中資料訓練隨機森林分類器。
data = pd.read_csv(DATA_FILE)
X = data[FEATURES]
y = data["survived"]
model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
model.fit(X, y)

with st.form("passenger_form"):
    st.subheader("乘客資料")
    col1, col2 = st.columns(2)
    with col1:
        pclass = st.selectbox("艙等", [1, 2, 3], format_func=lambda value: f"{value} 等艙")
        sex_label = st.selectbox("性別", ["女性", "男性"])
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        fare = st.number_input("船票費用", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
    with col2:
        sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
        embarked_label = st.selectbox("登船港口", ["南安普敦 (S)", "瑟堡 (C)", "皇后鎮 (Q)"])
    submitted = st.form_submit_button("預測生存結果", type="primary")

if submitted:
    # 輸入欄位使用與 prepare_data.py 相同的數字編碼。
    sex = 0 if sex_label == "女性" else 1
    embarked_code = {"瑟堡 (C)": 0, "皇后鎮 (Q)": 1, "南安普敦 (S)": 2}[embarked_label]
    passenger = pd.DataFrame(
        [[pclass, sex, age, sibsp, parch, fare, embarked_code]], columns=FEATURES
    )
    prediction = int(model.predict(passenger)[0])
    survival_probability = float(model.predict_proba(passenger)[0][1])
    if prediction == 1:
        st.success(f"預測結果：可能生存（模型機率 {survival_probability:.1%}）")
    else:
        st.warning(f"預測結果：可能未能生存（生存機率 {survival_probability:.1%}）")
    st.caption("此結果為教學用途的模型估計，不代表個人實際結果。")
