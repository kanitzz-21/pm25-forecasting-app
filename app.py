import json
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="PM2.5 Forecasting App", layout="centered")

@st.cache_resource
def load_model_and_params():
    model = tf.keras.models.load_model("pm25_model.keras")
    with open("scaler_params.json", "r", encoding="utf-8") as f:
        params = json.load(f)
    return model, params

model, params = load_model_and_params()
look_back = params["look_back"]
data_min = params["data_min_"]
data_max = params["data_max_"]

def transform_vals(arr):
    return (arr - data_min) / (data_max - data_min)

def inverse_vals(arr):
    return arr * (data_max - data_min) + data_min

st.title("PM2.5 Sequential Forecasting App")
st.write(f"ป้อนค่า PM2.5 ย้อนหลังอย่างน้อย **{look_back}** ค่า เพื่อพยากรณ์ค่าถัดไป")

default_vals = "35.0, 38.2, 41.0, 39.5, 42.1, 44.0, 40.8, 37.6, 36.0, 34.5, 39.0, 43.2, 45.0, 41.8"
values_text = st.text_area("ค่า PM2.5 ย้อนหลัง (คั่นด้วยจุลภาค)", value=default_vals, height=100)

if st.button("พยากรณ์ค่าถัดไป"):
    try:
        raw_list = [float(x.strip()) for x in values_text.replace("\n", ",").split(",") if x.strip()]
        if len(raw_list) < look_back:
            st.warning(f"กรุณาป้อนค่าอย่างน้อย {look_back} ค่า (ปัจจุบันป้อนมา {len(raw_list)} ค่า)")
        else:
            window = np.array(raw_list[-look_back:], dtype=np.float32)
            scaled_window = transform_vals(window).reshape(1, look_back, 1)
            pred_scaled = model.predict(scaled_window, verbose=0)[0, 0]
            pred_pm25 = float(inverse_vals(pred_scaled))

            st.success(f"ค่า PM2.5 ที่พยากรณ์ในก้าวถัดไป: **{pred_pm25:.2f}**")

            fig, ax = plt.subplots(figsize=(8, 4))
            x_hist = np.arange(1, look_back + 1)
            ax.plot(x_hist, window, marker="o", label="Historical PM2.5")
            ax.plot([look_back, look_back + 1], [window[-1], pred_pm25], marker="o", linestyle="--", color="red", label="Predicted Next Step")
            ax.set_xlabel("Time Step")
            ax.set_ylabel("PM2.5")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

            st.caption(
                "หมายเหตุ (Responsible AI): โมเดลพยากรณ์จากแนวโน้มย้อนหลังของชุดข้อมูลที่เทรน "
                "ไม่สามารถคาดการณ์เหตุการณ์ฉับพลันได้ ควรใช้เพื่อการศึกษาและตรวจสอบควบคู่กับข้อมูลทางการ"
            )
    except Exception as e:
        st.error(f"เกิดข้อผิดพลาด: {e}")