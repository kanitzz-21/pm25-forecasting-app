import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="PM2.5 Sequential Forecasting Studio",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .hero-banner {
        background: linear-gradient(120deg, #0b1f3a 0%, #164e87 55%, #1d70b8 100%);
        padding: 22px 26px;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 18px;
    }
    .hero-banner h1 { color: #ffffff !important; font-size: 1.85rem; margin: 0 0 6px 0; }
    .hero-banner p { color: #e2e8f0; margin: 0; font-size: 0.95rem; }
    .section-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 16px;
    }
    .status-banner {
        padding: 14px 18px;
        border-radius: 12px;
        border-left: 6px solid;
        margin: 14px 0 18px 0;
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

@st.cache_resource
def load_model_and_params():
    model = tf.keras.models.load_model("pm25_model.keras")
    with open("scaler_params.json", "r", encoding="utf-8") as f:
        params = json.load(f)
    return model, params

@st.cache_data(show_spinner=False)
def load_bkk_pm25():
    url = "https://raw.githubusercontent.com/prasertcbs/basic-dataset/master/bangkok-air-quality.csv"
    df = pd.read_csv(url)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    pm_col = next((c for c in df.columns if "pm25" in c.lower()), None)
    if pm_col is None:
        return None
    s = pd.to_numeric(df[pm_col], errors="coerce").interpolate(method="linear").bfill().ffill().dropna()
    dates = df["date"].dt.strftime("%Y-%m-%d").tolist() if "date" in df.columns else [str(i) for i in range(len(s))]
    return pd.DataFrame({"date": dates[:len(s)], "pm25": s.values})

try:
    model, params = load_model_and_params()
except Exception as e:
    st.error(f"โหลดโมเดลหรือ scaler_params.json ไม่สำเร็จ: {e}")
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
        return "ดีมาก (อากาศสะอาด)", "#ecfdf5", "#065f46", "#10b981", "ทำกิจกรรมกลางแจ้งได้ตามปกติ"
    elif val <= 25.0:
        return "ดี (คุณภาพอากาศดี)", "#f0fdf4", "#166534", "#22c55e", "ทำกิจกรรมกลางแจ้งได้ตามปกติ"
    elif val <= 37.5:
        return "ปานกลาง", "#fefce8", "#854d0e", "#eab308", "ผู้ที่ต้องดูแลสุขภาพควรสังเกตอาการผิดปกติ"
    elif val <= 75.0:
        return "เริ่มมีผลกระทบต่อสุขภาพ", "#fff7ed", "#9a3412", "#f97316", "ควรลดกิจกรรมกลางแจ้งที่ใช้แรงมากและสวมหน้ากาก"
    else:
        return "มีผลกระทบต่อสุขภาพ", "#fef2f2", "#991b1b", "#ef4444", "ควรหลีกเลี่ยงกิจกรรมกลางแจ้งและติดตามประกาศทางการ"

def generate_random_seq(mode, n_points):
    rng = np.random.default_rng()
    if mode == "อากาศดี (12–20)":
        base = rng.uniform(12.0, 20.0, size=n_points)
    elif mode == "ระดับปานกลาง (26–42)":
        base = rng.uniform(26.0, 42.0, size=n_points)
    else:
        base = np.linspace(45.0, 72.0, n_points) + rng.normal(0, 4.0, size=n_points)
    return np.clip(base, 5.0, 150.0)

bkk_df = load_bkk_pm25()

if "current_window" not in st.session_state:
    if bkk_df is not None and len(bkk_df) >= look_back:
        st.session_state.current_window = bkk_df["pm25"].tail(look_back).to_numpy(dtype=np.float32)
        st.session_state.source_label = f"ข้อมูลจริงล่าสุดจาก bangkok-air-quality.csv ({bkk_df['date'].iloc[-look_back]} ถึง {bkk_df['date'].iloc[-1]})"
    else:
        st.session_state.current_window = generate_random_seq("ระดับปานกลาง (26–42)", look_back).astype(np.float32)
        st.session_state.source_label = "ข้อมูลจำลองเริ่มต้น"

with st.sidebar:
    st.markdown("### ⚡ เลือกข้อมูลอัตโนมัติ (ไม่ต้องพิมพ์)")

    if bkk_df is not None and len(bkk_df) >= look_back:
        max_start = len(bkk_df) - look_back
        start_idx = st.slider("เลือกจุดเริ่มต้นในชุดข้อมูลจริง", min_value=0, max_value=max_start, value=max_start)
        if st.button("📥 ดึงช่วงเวลานี้จากชุดข้อมูลจริง", use_container_width=True):
            sub = bkk_df.iloc[start_idx : start_idx + look_back]
            st.session_state.current_window = sub["pm25"].to_numpy(dtype=np.float32)
            st.session_state.source_label = f"ชุดข้อมูลจริง ({sub['date'].iloc[0]} ถึง {sub['date'].iloc[-1]})"
            st.rerun()

    st.markdown("---")
    rand_mode = st.selectbox("โหมดสุ่มชุดตัวเลข", ["อากาศดี (12–20)", "ระดับปานกลาง (26–42)", "แนวโน้มฝุ่นสูง (45–72)"])
    if st.button("🎲 สุ่มชุดข้อมูลใหม่", use_container_width=True):
        st.session_state.current_window = generate_random_seq(rand_mode, look_back).astype(np.float32)
        st.session_state.source_label = f"สุ่มอัตโนมัติ ({rand_mode})"
        st.rerun()

    st.markdown("---")
    st.write(f"- **Window (`look_back`):** {look_back} จุด")
    st.write(f"- **ช่วงสเกล Train:** {data_min:.1f} – {data_max:.1f}")

st.markdown("""
<div class="hero-banner">
    <h1>🌫️ PM2.5 Sequential Forecasting Studio</h1>
    <p>กดเลือกช่วงข้อมูลจริง สุ่มชุดข้อมูล หรือกดพยากรณ์ได้ทันทีโดยไม่ต้องพิมพ์ตัวเลขเอง</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📈 พยากรณ์และกราฟ", "📋 ค่าที่ใช้ทำนาย", "🛡️ Responsible AI & ข้อจำกัด"])

with tab1:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.caption(f"**แหล่งข้อมูลปัจจุบัน:** {st.session_state.source_label}")
    run_btn = st.button("🚀 พยากรณ์ค่าถัดไปทันที", type="primary", use_container_width=True)

    window = np.asarray(st.session_state.current_window, dtype=np.float32)
    if run_btn or "auto_pred" not in st.session_state:
        scaled_window = transform_vals(window).reshape(1, look_back, 1)
        pred_scaled = model.predict(scaled_window, verbose=0)[0, 0]
        st.session_state.auto_pred = max(0.0, float(inverse_vals(pred_scaled)))

    pred_pm25 = float(st.session_state.auto_pred)
    latest_val = float(window[-1])
    delta_val = pred_pm25 - latest_val

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ค่าล่าสุด (t)", f"{latest_val:.2f}")
    c2.metric("พยากรณ์ถัดไป (t+1)", f"{pred_pm25:.2f}", delta=f"{delta_val:+.2f}")
    c3.metric("ค่าเฉลี่ยย้อนหลัง", f"{np.mean(window):.2f}")
    c4.metric("ค่าสูงสุดย้อนหลัง", f"{np.max(window):.2f}")

    level_label, bg_col, txt_col, border_col, advice = classify_pm25(pred_pm25)
    st.markdown(
        f"""
        <div class="status-banner" style="background:{bg_col}; color:{txt_col}; border-left-color:{border_col};">
            <div style="font-weight:700;">ระดับคุณภาพอากาศที่คาดการณ์: {level_label}</div>
            <div style="font-size:0.92rem; margin-top:4px;">{advice}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    x_hist = np.arange(1, look_back + 1)
    ax.axhline(37.5, color="#eab308", linestyle=":", linewidth=1.1, label="Threshold 37.5")
    ax.axhline(75.0, color="#ef4444", linestyle=":", linewidth=1.1, label="Threshold 75.0")
    ax.plot(x_hist, window, marker="o", linewidth=2.2, color="#1d4ed8", label="Historical PM2.5")
    ax.plot([look_back, look_back + 1], [latest_val, pred_pm25], marker="o", linewidth=2.2, linestyle="--", color="#dc2626", label="Predicted Next Step")
    ax.annotate(f"{pred_pm25:.2f}", xy=(look_back + 1, pred_pm25), xytext=(0, 10), textcoords="offset points", ha="center", fontweight="bold", color="#b91c1c")
    ax.set_title("Historical PM2.5 Sequence & Next-Step Forecast", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("PM2.5")
    ax.legend(loc="upper left", fontsize=8.8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    hist_df = pd.DataFrame({
        "Step": [f"t-{look_back - 1 - i}" if i < look_back - 1 else "t (ล่าสุด)" for i in range(look_back)],
        "PM2.5": np.round(window, 2)
    })
    st.dataframe(hist_df, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("""
    - **แหล่งข้อมูล:** `bangkok-air-quality.csv` จาก `prasertcbs/basic-dataset` บน GitHub
    - **ข้อจำกัด:** โมเดลพยากรณ์จากลำดับค่าในอดีต จึงอาจคาดการณ์เหตุการณ์ฉับพลันหรือการพุ่งสูงกะทันหันได้ไม่แม่นยำ และไม่ได้รวมปัจจัยอุตุนิยมวิทยาแบบเรียลไทม์
    - **Responsible AI:** ใช้เพื่อการศึกษาและการวิเคราะห์เบื้องต้นเท่านั้น ไม่ใช้แทนคำเตือนฉุกเฉินหรือคำแนะนำทางการแพทย์ ควรตรวจสอบควบคู่กับประกาศทางการ
    """)
    st.markdown('</div>', unsafe_allow_html=True)
