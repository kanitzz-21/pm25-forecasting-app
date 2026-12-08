import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

# --- ตั้งค่าหน้าเว็บ ---
st.set_page_config(
    page_title="PM2.5 Sequential Forecasting Dashboard",
    page_icon="🌫️",
    layout="wide"
)

# --- ตกแต่ง CSS เพิ่มความเรียบร้อยให้การ์ดและปุ่ม ---
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 22px 26px;
        border-radius: 14px;
        color: white;
        margin-bottom: 18px;
    }
    .main-header h1 {
        color: white !important;
        margin: 0 0 6px 0;
        font-size: 1.85rem;
    }
    .main-header p {
        color: #dbeafe;
        margin: 0;
        font-size: 0.95rem;
    }
    .status-box {
        padding: 14px 18px;
        border-radius: 10px;
        margin: 12px 0 18px 0;
        font-weight: 500;
        border-left: 6px solid;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# --- โหลดโมเดลและพารามิเตอร์ Scaler ---
@st.cache_resource
def load_model_and_params():
    model = tf.keras.models.load_model("pm25_model.keras")
    with open("scaler_params.json", "r", encoding="utf-8") as f:
        params = json.load(f)
    return model, params

try:
    model, params = load_model_and_params()
except Exception as e:
    st.error(f"ไม่สามารถโหลดไฟล์ pm25_model.keras หรือ scaler_params.json ได้: {e}")
    st.stop()

look_back = int(params.get("look_back", 14))
data_min = float(params["data_min_"])
data_max = float(params["data_max_"])

def transform_vals(arr):
    denom = (data_max - data_min) if (data_max - data_min) != 0 else 1.0
    return (arr - data_min) / denom

def inverse_vals(arr):
    return arr * (data_max - data_min) + data_min

def classify_pm25(val):
    if val <= 15.0:
        return "ดีมาก (อากาศสะอาด)", "#ecfdf5", "#065f46", "#10b981", "คุณภาพอากาศอยู่ในเกณฑ์ดีมาก สามารถทำกิจกรรมกลางแจ้งได้ตามปกติ"
    elif val <= 25.0:
        return "ดี (คุณภาพอากาศดี)", "#f0fdf4", "#166534", "#22c55e", "คุณภาพอากาศดี สามารถทำกิจกรรมกลางแจ้งและท่องเที่ยวได้ตามปกติ"
    elif val <= 37.5:
        return "ปานกลาง (เริ่มมีผลต่อผู้ที่ควรระวัง)", "#fefce8", "#854d0e", "#eab308", "ประชาชนทั่วไปทำกิจกรรมได้ตามปกติ ผู้ที่ต้องดูแลสุขภาพควรสังเกตอาการผิดปกติ"
    elif val <= 75.0:
        return "เริ่มมีผลกระทบต่อสุขภาพ", "#fff7ed", "#9a3412", "#f97316", "ควรลดระยะเวลาทำกิจกรรมกลางแจ้งที่ใช้แรงมาก และสวมหน้ากากป้องกันฝุ่นเมื่อออกนอกอาคาร"
    else:
        return "มีผลกระทบต่อสุขภาพ", "#fef2f2", "#991b1b", "#ef4444", "ควรหลีกเลี่ยงกิจกรรมกลางแจ้ง ปิดประตูหน้าต่าง และติดตามประกาศจากหน่วยงานทางการอย่างใกล้ชิด"

PRESETS = {
    "แนวโน้มฝุ่นสูงต่อเนื่อง (~65-77)": "21, 32, 13, 43, 45, 62, 43, 56, 45, 75, 67, 65, 57, 65, 77",
    "ระดับปานกลางผันผวน (34-45)": "35.0, 38.2, 41.0, 39.5, 42.1, 44.0, 40.8, 37.6, 36.0, 34.5, 39.0, 43.2, 45.0, 41.8",
    "ระดับต่ำ / อากาศดี (13-18)": "14.2, 15.0, 13.8, 16.5, 18.0, 17.2, 15.4, 14.9, 13.5, 16.0, 17.8, 16.4, 15.1, 14.6",
}

if "pm_input_text" not in st.session_state:
    st.session_state.pm_input_text = PRESETS["แนวโน้มฝุ่นสูงต่อเนื่อง (~65-77)"]

# --- ส่วนหัว Dashboard ---
st.markdown("""
<div class="main-header">
    <h1>🌫️ PM2.5 Sequential Forecasting Dashboard</h1>
    <p>ระบบพยากรณ์ค่าฝุ่น PM2.5 เชิงลำดับเวลาด้วย Sequential Deep Learning (Project 2: Sequential Learning)</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "📊 พยากรณ์และวิเคราะห์กราฟ",
    "📘 ข้อมูลโมเดลและวิธีใช้งาน",
    "🛡️ Responsible AI & ข้อจำกัด"
])

with tab1:
    left_col, right_col = st.columns([1.05, 1.35], gap="large")

    with left_col:
        st.subheader("1. กำหนดข้อมูลนำเข้า")

        preset_choice = st.selectbox("เลือกชุดข้อมูลตัวอย่าง:", list(PRESETS.keys()))
        if st.button("ใช้ชุดตัวอย่างนี้", use_container_width=True):
            st.session_state.pm_input_text = PRESETS[preset_choice]
            st.rerun()

        uploaded_csv = st.file_uploader("หรืออัปโหลดไฟล์ CSV (ดึงค่าจากคอลัมน์ pm25 ล่าสุด)", type=["csv"])
        if uploaded_csv is not None:
            try:
                up_df = pd.read_csv(uploaded_csv)
                pm_cols = [c for c in up_df.columns if "pm25" in c.lower() or "pm2.5" in c.lower()]
                if pm_cols:
                    series_clean = pd.to_numeric(up_df[pm_cols[0]], errors="coerce").dropna().tail(max(look_back, 20))
                    if len(series_clean) >= look_back:
                        st.session_state.pm_input_text = ", ".join([f"{v:.1f}" for v in series_clean.values])
                        st.success(f"ดึงค่าจากคอลัมน์ `{pm_cols[0]}` จำนวน {len(series_clean)} ค่าเรียบร้อย")
                    else:
                        st.warning(f"ในไฟล์มีข้อมูลที่ใช้งานได้เพียง {len(series_clean)} ค่า (ต้องการอย่างน้อย {look_back} ค่า)")
                else:
                    st.warning("ไม่พบคอลัมน์ที่เกี่ยวข้องกับ PM2.5 ในไฟล์ CSV")
            except Exception as e:
                st.error(f"อ่านไฟล์ CSV ไม่สำเร็จ: {e}")

        values_text = st.text_area(
            f"ค่า PM2.5 ย้อนหลัง (คั่นด้วยจุลภาค อย่างน้อย {look_back} ค่า)",
            key="pm_input_text",
            height=110
        )

        run_btn = st.button("🚀 พยากรณ์ค่าถัดไป", type="primary", use_container_width=True)

        st.markdown("---")
        st.caption(f"**Window Size (`look_back`):** {look_back} ก้าวเวลา | **ช่วงสเกล Train:** {data_min:.1f} – {data_max:.1f}")

    with right_col:
        st.subheader("2. ผลการพยากรณ์และกราฟ")

        if run_btn or "last_result" in st.session_state:
            if run_btn:
                try:
                    raw_list = [
                        float(x.strip())
                        for x in values_text.replace("\n", ",").split(",")
                        if x.strip() != ""
                    ]
                    if len(raw_list) < look_back:
                        st.warning(f"กรุณาป้อนตัวเลขอย่างน้อย {look_back} ค่า (ปัจจุบันป้อนมา {len(raw_list)} ค่า)")
                    else:
                        window = np.array(raw_list[-look_back:], dtype=np.float32)
                        scaled_window = transform_vals(window).reshape(1, look_back, 1)
                        pred_scaled = model.predict(scaled_window, verbose=0)[0, 0]
                        pred_pm25 = max(0.0, float(inverse_vals(pred_scaled)))
                        st.session_state.last_result = {
                            "window": window,
                            "pred": pred_pm25
                        }
                except ValueError:
                    st.error("รูปแบบข้อมูลไม่ถูกต้อง กรุณาป้อนเฉพาะตัวเลขคั่นด้วยเครื่องหมายจุลภาค (,)")
                except Exception as e:
                    st.error(f"เกิดข้อผิดพลาดระหว่างพยากรณ์: {e}")

            if "last_result" in st.session_state:
                window = st.session_state.last_result["window"]
                pred_pm25 = st.session_state.last_result["pred"]
                latest_val = float(window[-1])
                delta_val = pred_pm25 - latest_val
                avg_val = float(np.mean(window))
                max_val = float(np.max(window))

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("ค่าล่าสุด (t)", f"{latest_val:.2f}")
                m2.metric("พยากรณ์ถัดไป (t+1)", f"{pred_pm25:.2f}", delta=f"{delta_val:+.2f}")
                m3.metric("ค่าเฉลี่ยหน้าต่าง", f"{avg_val:.2f}")
                m4.metric("ค่าสูงสุดย้อนหลัง", f"{max_val:.2f}")

                level_label, bg_col, txt_col, border_col, advice = classify_pm25(pred_pm25)
                st.markdown(
                    f"""
                    <div class="status-box" style="background-color:{bg_col}; color:{txt_col}; border-left-color:{border_col};">
                        <div>ระดับคุณภาพอากาศจากค่าพยากรณ์: <strong>{level_label}</strong></div>
                        <div style="font-size:0.9rem; margin-top:4px; font-weight:400;">{advice}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # วาดกราฟเปรียบเทียบข้อมูลย้อนหลังและค่าพยากรณ์ถัดไป
                fig, ax = plt.subplots(figsize=(8.5, 4.2))
                x_hist = np.arange(1, look_back + 1)
                ax.plot(
                    x_hist, window,
                    marker="o", markersize=5, linewidth=2,
                    color="#1d4ed8", label="Historical PM2.5"
                )
                ax.plot(
                    [look_back, look_back + 1],
                    [latest_val, pred_pm25],
                    marker="o", markersize=6, linewidth=2, linestyle="--",
                    color="#dc2626", label="Predicted Next Step"
                )
                ax.scatter([look_back + 1], [pred_pm25], color="#dc2626", s=70, zorder=5)
                ax.annotate(
                    f"{pred_pm25:.2f}",
                    xy=(look_back + 1, pred_pm25),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color="#dc2626"
                )
                ax.set_title("Historical PM2.5 Sequence & Next-Step Forecast", fontsize=11.5, fontweight="bold", pad=10)
                ax.set_xlabel("Time Step in Sliding Window", fontsize=10)
                ax.set_ylabel("PM2.5 Concentration", fontsize=10)
                ax.set_xticks(list(range(1, look_back + 2)))
                ax.legend(loc="best", frameon=True)
                ax.grid(True, linestyle=":", alpha=0.5)
                plt.tight_layout()
                st.pyplot(fig)

                with st.expander("📋 ดูตารางค่าข้อมูลย้อนหลังที่ใช้ทำนาย"):
                    hist_df = pd.DataFrame({
                        "ลำดับเวลา": [f"t-{look_back - 1 - i}" if i < look_back - 1 else "t (ล่าสุด)" for i in range(look_back)],
                        "ค่า PM2.5": np.round(window, 2)
                    })
                    st.dataframe(hist_df, use_container_width=True, hide_index=True)
        else:
            st.info("กดปุ่ม **พยากรณ์ค่าถัดไป** เพื่อแสดงผลลัพธ์ กราฟ และระดับคุณภาพอากาศ")

with tab2:
    st.subheader("ภาพรวมระบบและแหล่งข้อมูล")
    st.markdown("""
    * **แหล่งที่มาของข้อมูล (Dataset):** ชุดข้อมูลคุณภาพอากาศของกรุงเทพมหานคร (`bangkok-air-quality.csv`) จากคลังข้อมูลเปิด `prasertcbs/basic-dataset` บน GitHub
    * **การเตรียมข้อมูลและการกัน Data Leakage:** แปลงวันที่และเรียงลำดับเวลา เติมค่าว่างตามลำดับ แบ่งข้อมูลเป็น Train / Validation / Test แบบเรียงตามลำดับเวลา Fit `MinMaxScaler` เฉพาะกับ Training Set และสร้าง Sliding Window (`look_back`)
    * **การทดลองเปรียบเทียบโมเดล:** เปรียบเทียบประสิทธิภาพระหว่าง **Naïve Baseline** กับโมเดล **Sequential Deep Learning (LSTM / GRU)** โดยประเมินด้วย **MAE**, **RMSE** และ **MAPE** บน Test Set
    * **วิธีใช้งานแอปพลิเคชัน:** เลือกชุดข้อมูลตัวอย่าง อัปโหลดไฟล์ CSV หรือกรอกตัวเลข PM2.5 คั่นด้วยจุลภาคอย่างน้อยตามจำนวน `look_back` แล้วกดปุ่ม **พยากรณ์ค่าถัดไป**
    """)

with tab3:
    st.subheader("Responsible AI และข้อจำกัดของระบบ")
    st.markdown("""
    * **ข้อจำกัดด้านการพยากรณ์:** โมเดลเรียนรู้รูปแบบลำดับเวลาจากข้อมูลในอดีต จึงอาจเกิดความคลาดเคลื่อนสูงในช่วงที่ค่าฝุ่นพุ่งสูงกะทันหัน เปลี่ยนฤดูกาล หรือเกิดเหตุการณ์ฉับพลันที่ไม่มีสัญญาณเตือนล่วงหน้าในชุดข้อมูล
    * **ข้อจำกัดด้านตัวแปร:** การพยากรณ์ที่อิงเฉพาะลำดับค่า PM2.5 ย้อนหลัง ไม่ได้รวมปัจจัยสภาพอากาศแบบเรียลไทม์ เช่น ทิศทางลม ความเร็วลม ปริมาณฝน หรือแหล่งกำเนิดมลพิษเฉพาะจุด
    * **แนวทางการใช้งานอย่างรับผิดชอบ:** แอปพลิเคชันนี้พัฒนาขึ้นเพื่อวัตถุประสงค์ทางการศึกษาและการวิเคราะห์เชิงทดลอง ไม่ควรใช้แทนระบบเตือนภัยฉุกเฉินหรือคำแนะนำทางการแพทย์ และควรตรวจสอบข้อมูลควบคู่กับประกาศจากหน่วยงานทางการเสมอ
    """)
