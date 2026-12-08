import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

# --- 1. ตั้งค่าหน้าเว็บ ---
st.set_page_config(
    page_title="PM2.5 Sequential Forecasting Studio",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. ตกแต่ง CSS ให้หน้าเว็บดูสะอาด ทันสมัย และเป็นระเบียบ ---
st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(120deg, #0b1f3a 0%, #164e87 55%, #1d70b8 100%);
        padding: 24px 28px;
        border-radius: 16px;
        color: #ffffff;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.12);
        margin-bottom: 20px;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #e0f2fe;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .hero-banner h1 {
        color: #ffffff !important;
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0 0 6px 0;
        line-height: 1.25;
    }
    .hero-banner p {
        color: #e2e8f0;
        margin: 0;
        font-size: 0.96rem;
    }
    .section-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 16px;
    }
    .status-banner {
        padding: 15px 18px;
        border-radius: 12px;
        border-left: 6px solid;
        margin: 14px 0 18px 0;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .status-title {
        font-size: 1.02rem;
        font-weight: 700;
        margin-bottom: 4px;
    }
    .status-desc {
        font-size: 0.92rem;
        line-height: 1.45;
    }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 12px 14px;
        border-radius: 12px;
    }
    .stButton > button[kind="primary"] {
        border-radius: 10px;
        height: 2.8rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# --- 3. โหลดโมเดลและพารามิเตอร์ Scaler ---
@st.cache_resource
def load_model_and_params():
    model = tf.keras.models.load_model("pm25_model.keras")
    with open("scaler_params.json", "r", encoding="utf-8") as f:
        params = json.load(f)
    return model, params

try:
    model, params = load_model_and_params()
except Exception as e:
    st.error(f"ไม่สามารถโหลดไฟล์ `pm25_model.keras` หรือ `scaler_params.json` ได้: {e}")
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
        return (
            "ดีมาก (อากาศสะอาด)",
            "#ecfdf5", "#065f46", "#10b981",
            "ค่าฝุ่นอยู่ในเกณฑ์ดีมาก สามารถทำกิจกรรมกลางแจ้งได้ตามปกติ"
        )
    elif val <= 25.0:
        return (
            "ดี (คุณภาพอากาศดี)",
            "#f0fdf4", "#166534", "#22c55e",
            "คุณภาพอากาศดี สามารถทำกิจกรรมกลางแจ้งและท่องเที่ยวได้ตามปกติ"
        )
    elif val <= 37.5:
        return (
            "ปานกลาง (เริ่มมีผลต่อผู้ที่ควรระวัง)",
            "#fefce8", "#854d0e", "#eab308",
            "บุคคลทั่วไปทำกิจกรรมได้ตามปกติ ผู้ที่ต้องดูแลสุขภาพเป็นพิเศษควรสังเกตอาการ"
        )
    elif val <= 75.0:
        return (
            "เริ่มมีผลกระทบต่อสุขภาพ",
            "#fff7ed", "#9a3412", "#f97316",
            "ควรลดระยะเวลาทำกิจกรรมกลางแจ้งที่ใช้แรงมาก และสวมหน้ากากป้องกันฝุ่นเมื่อออกนอกอาคาร"
        )
    else:
        return (
            "มีผลกระทบต่อสุขภาพ",
            "#fef2f2", "#991b1b", "#ef4444",
            "ควรหลีกเลี่ยงกิจกรรมกลางแจ้ง ปิดประตูหน้าต่าง และติดตามประกาศจากหน่วยงานทางการอย่างใกล้ชิด"
        )

PRESETS = {
    "แนวโน้มฝุ่นสูงต่อเนื่อง (65–77)": "21, 32, 13, 43, 45, 62, 43, 56, 45, 75, 67, 65, 57, 65, 77",
    "ระดับปานกลางผันผวน (34–45)": "35.0, 38.2, 41.0, 39.5, 42.1, 44.0, 40.8, 37.6, 36.0, 34.5, 39.0, 43.2, 45.0, 41.8",
    "ระดับต่ำ / อากาศดี (13–18)": "14.2, 15.0, 13.8, 16.5, 18.0, 17.2, 15.4, 14.9, 13.5, 16.0, 17.8, 16.4, 15.1, 14.6",
}

if "pm_input_text" not in st.session_state:
    st.session_state.pm_input_text = PRESETS["แนวโน้มฝุ่นสูงต่อเนื่อง (65–77)"]

# --- 4. แถบด้านข้าง (Sidebar) จัดฟีเจอร์ตั้งค่าและนำเข้าข้อมูล ---
with st.sidebar:
    st.markdown("### ⚙️ ตั้งค่าและนำเข้าข้อมูล")
    st.caption("เลือกชุดข้อมูลตัวอย่างหรืออัปโหลดไฟล์ CSV เพื่อเติมค่า PM2.5 ย้อนหลัง")

    preset_choice = st.selectbox("ชุดข้อมูลตัวอย่าง", list(PRESETS.keys()))
    if st.button("โหลดชุดตัวอย่าง", use_container_width=True):
        st.session_state.pm_input_text = PRESETS[preset_choice]
        st.rerun()

    st.markdown("---")
    uploaded_csv = st.file_uploader("อัปโหลดไฟล์ CSV", type=["csv"])
    if uploaded_csv is not None:
        try:
            up_df = pd.read_csv(uploaded_csv)
            pm_cols = [c for c in up_df.columns if "pm25" in c.lower() or "pm2.5" in c.lower()]
            if pm_cols:
                series_clean = pd.to_numeric(up_df[pm_cols[0]], errors="coerce").dropna().tail(max(look_back, 20))
                if len(series_clean) >= look_back:
                    st.session_state.pm_input_text = ", ".join([f"{v:.1f}" for v in series_clean.values])
                    st.success(f"โหลด `{pm_cols[0]}` ({len(series_clean)} ค่า) แล้ว")
                else:
                    st.warning(f"มีข้อมูลที่ใช้งานได้เพียง {len(series_clean)} ค่า (ต้องใช้ ≥ {look_back} ค่า)")
            else:
                st.warning("ไม่พบคอลัมน์ PM2.5 ในไฟล์ CSV")
        except Exception as e:
            st.error(f"อ่านไฟล์ไม่สำเร็จ: {e}")

    st.markdown("---")
    st.markdown("### 📌 ข้อมูลโมเดล")
    st.write(f"- **Window (`look_back`):** {look_back} ก้าวเวลา")
    st.write(f"- **ช่วงสเกล Train:** {data_min:.1f} – {data_max:.1f}")
    st.write("- **ชุดข้อมูลอ้างอิง:** `bangkok-air-quality.csv`")

# --- 5. ส่วนหัวหลัก (Hero Banner) ---
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">PROJECT 2 • SEQUENTIAL LEARNING • PM2.5 FORECASTING</div>
    <h1>🌫️ PM2.5 Sequential Forecasting Studio</h1>
    <p>ระบบพยากรณ์ค่าฝุ่น PM2.5 ล่วงหน้า 1 ก้าวเวลา ด้วยโมเดล Sequential Deep Learning พร้อมแดชบอร์ดแสดงแนวโน้มและระดับคุณภาพอากาศ</p>
</div>
""", unsafe_allow_html=True)

# --- 6. แท็บหลักของระบบ ---
tab_pred, tab_data, tab_about, tab_rai = st.tabs([
    "📈 พยากรณ์และกราฟ",
    "📋 ตารางและสถิติย้อนหลัง",
    "🗂️ ข้อมูลและวิธีใช้งาน",
    "🛡️ Responsible AI"
])

with tab_pred:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(f"#### ป้อนค่า PM2.5 ย้อนหลัง (คั่นด้วยจุลภาค อย่างน้อย {look_back} ค่า)")
    values_text = st.text_area(
        "ลำดับค่า PM2.5 ย้อนหลัง",
        key="pm_input_text",
        height=88,
        label_visibility="collapsed"
    )
    run_btn = st.button("🚀 พยากรณ์ค่าถัดไป", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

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
            st.error("กรุณาป้อนเฉพาะตัวเลขที่คั่นด้วยเครื่องหมายจุลภาค (,)")
        except Exception as e:
            st.error(f"เกิดข้อผิดพลาดระหว่างการพยากรณ์: {e}")

    if "last_result" in st.session_state:
        window = st.session_state.last_result["window"]
        pred_pm25 = st.session_state.last_result["pred"]
        latest_val = float(window[-1])
        delta_val = pred_pm25 - latest_val
        avg_val = float(np.mean(window))
        max_val = float(np.max(window))

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### สรุปผลการพยากรณ์")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("ค่าล่าสุด (t)", f"{latest_val:.2f}")
        k2.metric("พยากรณ์ถัดไป (t+1)", f"{pred_pm25:.2f}", delta=f"{delta_val:+.2f}")
        k3.metric("ค่าเฉลี่ยย้อนหลัง", f"{avg_val:.2f}")
        k4.metric("ค่าสูงสุดย้อนหลัง", f"{max_val:.2f}")

        level_label, bg_col, txt_col, border_col, advice = classify_pm25(pred_pm25)
        st.markdown(
            f"""
            <div class="status-banner" style="background:{bg_col}; color:{txt_col}; border-left-color:{border_col};">
                <div class="status-title">ระดับคุณภาพอากาศที่คาดการณ์: {level_label}</div>
                <div class="status-desc">{advice}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        fig, ax = plt.subplots(figsize=(9.5, 4.3))
        x_hist = np.arange(1, look_back + 1)

        ax.axhline(37.5, color="#eab308", linestyle=":", linewidth=1.1, alpha=0.8, label="Threshold 37.5")
        ax.axhline(75.0, color="#ef4444", linestyle=":", linewidth=1.1, alpha=0.8, label="Threshold 75.0")

        ax.plot(
            x_hist, window,
            marker="o", markersize=5.5, linewidth=2.2,
            color="#1d4ed8", label="Historical PM2.5"
        )
        ax.plot(
            [look_back, look_back + 1],
            [latest_val, pred_pm25],
            marker="o", markersize=6.5, linewidth=2.2, linestyle="--",
            color="#dc2626", label="Predicted Next Step (t+1)"
        )
        ax.scatter([look_back + 1], [pred_pm25], color="#dc2626", s=85, zorder=6)
        ax.annotate(
            f"{pred_pm25:.2f}",
            xy=(look_back + 1, pred_pm25),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
            color="#b91c1c"
        )

        ax.set_title("Historical PM2.5 Sequence & Next-Step Forecast", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Time Step in Sliding Window", fontsize=10)
        ax.set_ylabel("PM2.5 Concentration", fontsize=10)
        ax.set_xticks(list(range(1, look_back + 2)))
        ax.legend(loc="upper left", frameon=True, fontsize=8.8)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("กดปุ่ม **🚀 พยากรณ์ค่าถัดไป** เพื่อดูการ์ดสรุปตัวเลข ระดับคุณภาพอากาศ และกราฟพยากรณ์")

with tab_data:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("#### ตารางและสถิติของข้อมูลย้อนหลังที่ใช้ทำนาย")
    if "last_result" in st.session_state:
        window = st.session_state.last_result["window"]
        s1, s2, s3 = st.columns(3)
        s1.metric("ค่าต่ำสุด", f"{np.min(window):.2f}")
        s2.metric("ค่ามัธยฐาน", f"{np.median(window):.2f}")
        s3.metric("ส่วนเบี่ยงเบนมาตรฐาน (SD)", f"{np.std(window):.2f}")

        hist_df = pd.DataFrame({
            "ลำดับในหน้าต่าง": np.arange(1, look_back + 1),
            "ตำแหน่งเวลา": [f"t-{look_back - 1 - i}" if i < look_back - 1 else "t (ล่าสุด)" for i in range(look_back)],
            "ค่า PM2.5": np.round(window, 2)
        })
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
    else:
        st.info("ยังไม่มีข้อมูลการพยากรณ์ล่าสุด กรุณากดพยากรณ์ในแท็บแรกก่อน")
    st.markdown('</div>', unsafe_allow_html=True)

with tab_about:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("#### แหล่งที่มาของข้อมูลและกระบวนการพัฒนา")
    st.markdown("""
    - **ชุดข้อมูลจริง:** `bangkok-air-quality.csv` จากคลังข้อมูลเปิด `prasertcbs/basic-dataset` บน GitHub
    - **การเตรียมข้อมูลและป้องกัน Data Leakage:** แปลงวันที่และเรียงลำดับจากเก่าไปใหม่ เติมค่าว่างตามลำดับเวลา แบ่ง Train / Validation / Test แบบเรียงตามลำดับเวลา Fit `MinMaxScaler` เฉพาะกับ Training Set และสร้าง Sliding Window (`look_back`)
    - **การทดลองเปรียบเทียบโมเดล:** เปรียบเทียบ **Naïve Baseline** กับโมเดล **Sequential Deep Learning (LSTM / GRU)** โดยประเมินด้วย **MAE**, **RMSE** และ **MAPE** บน Test Set
    """)
    st.markdown('</div>', unsafe_allow_html=True)

with tab_rai:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("#### Responsible AI และข้อจำกัดของระบบ")
    st.markdown("""
    - **ข้อจำกัดด้านการพยากรณ์:** โมเดลเรียนรู้รูปแบบลำดับเวลาจากข้อมูลในอดีต จึงอาจเกิดความคลาดเคลื่อนสูงในช่วงที่ค่าฝุ่นพุ่งสูงกะทันหัน เปลี่ยนฤดูกาล หรือเกิดเหตุการณ์ฉับพลันที่ไม่มีสัญญาณเตือนล่วงหน้า
    - **ข้อจำกัดด้านปัจจัยแวดล้อม:** การพยากรณ์ที่อิงเฉพาะลำดับค่า PM2.5 ย้อนหลัง ไม่ได้รวมปัจจัยสภาพอากาศแบบเรียลไทม์ เช่น ทิศทางลม ความเร็วลม ปริมาณฝน หรือแหล่งกำเนิดมลพิษเฉพาะจุด
    - **แนวทางการใช้งานอย่างรับผิดชอบ:** แอปพลิเคชันนี้ใช้เพื่อการศึกษาและการวิเคราะห์เชิงทดลอง ไม่ควรใช้แทนคำเตือนฉุกเฉินหรือคำแนะนำทางการแพทย์ และควรตรวจสอบข้อมูลควบคู่กับประกาศจากหน่วยงานทางการเสมอ
    """)
    st.markdown('</div>', unsafe_allow_html=True)
