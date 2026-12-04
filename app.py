"""鐵達尼號生存預測 Streamlit 網頁。"""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path(__file__).with_name("titanic_cleaned.csv")
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]

st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢", layout="centered")


@st.cache_data
def load_data():
    """讀取清理後 CSV；檔案不存在時先執行資料前處理。"""
    if not DATA_PATH.exists():
        from preprocess_data import build_dataset
        build_dataset(DATA_PATH)
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model(data):
    """以隨機森林訓練分類模型，並回傳測試集準確率。"""
    X, y = data[FEATURES], data["survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline([
        # 推論時也能處理可能缺漏的輸入欄位。
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced"
        )),
    ])
    model.fit(X_train, y_train)
    return model, model.score(X_test, y_test)


st.title("🚢 鐵達尼號生存預測")
st.write("輸入乘客資訊，使用隨機森林模型估計生存機率。這是教學示範，預測結果不代表真實個人風險。")

try:
    data = load_data()
    model, accuracy = train_model(data)
except Exception as exc:
    st.error(f"資料載入或模型訓練失敗：{exc}")
    st.info("請確認已安裝 requirements.txt 中的套件，並可取得 Seaborn 內建資料集。")
    st.stop()

st.caption(f"模型測試集準確率：{accuracy:.1%}｜訓練資料：{len(data)} 位乘客")
with st.form("passenger_form"):
    st.subheader("乘客資料")
    col1, col2 = st.columns(2)
    with col1:
        pclass = st.selectbox("船艙等級", [1, 2, 3], format_func=lambda x: f"{x} 等艙")
        sex_label = st.selectbox("性別", ["女性", "男性"])
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        fare = st.number_input("票價", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
    with col2:
        sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0)
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0)
        embarked_label = st.selectbox("登船港口", ["南安普敦（S）", "瑟堡（C）", "皇后鎮（Q）"])
    submitted = st.form_submit_button("預測生存機率", type="primary", use_container_width=True)

if submitted:
    # 表單類別編碼需與前處理時使用的編碼相同。
    embarked_code = {"南安普敦（S）": 0, "瑟堡（C）": 1, "皇后鎮（Q）": 2}[embarked_label]
    passenger = pd.DataFrame([{
        "pclass": pclass, "sex": 0 if sex_label == "女性" else 1,
        "age": age, "sibsp": sibsp, "parch": parch,
        "fare": fare, "embarked": embarked_code,
    }], columns=FEATURES)
    probability = model.predict_proba(passenger)[0][1]
    if probability >= 0.5:
        st.success(f"模型預測：較可能生存（生存機率 {probability:.1%}）")
    else:
        st.warning(f"模型預測：較可能未能生存（生存機率 {probability:.1%}）")
    st.progress(float(probability), text="生存機率")

with st.expander("資料與模型說明"):
    st.markdown("""
    - 資料來源：Seaborn 內建 Titanic 資料集。
    - 前處理：移除目標值缺失列、填補年齡與票價缺值，並將類別欄位編碼。
    - 模型：隨機森林分類器；保留 20% 資料作為分層測試集。
    - 本範例只用於機器學習教學，資料與模型有其限制。
    """)
