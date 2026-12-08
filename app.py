import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

# --- 1. ตั้งค่าหน้าเว็บ ---
st.set_page_config(
    page_title="PM2.5 Sequential Forecasting Studio",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. ตกแต่ง CSS ธีม Deep Ocean & Teal ให้กลมกลืนทั้งหน้า ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Prompt:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Prompt', sans-serif;
        color: #e2e8f0;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 15%, rgba(20, 184, 166, 0.18), transparent 38%),
            radial-gradient(circle at 88% 18%, rgba(56, 189, 248, 0.18), transparent 40%),
            radial-gradient(circle at 50% 90%, rgba(14, 165, 233, 0.12), transparent 45%),
            linear-gradient(160deg, #06101e 0%, #0b1d33 52%, #08232c 100%);
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }

    .hero-card {
        background: linear-gradient(125deg, rgba(14, 165, 233, 0.24) 0%, rgba(20, 184, 166, 0.22) 55%, rgba(15, 23, 42, 0.75) 100%);
        backdrop-filter: blur(12px);
        padding: 26px 30px;
        border-radius: 20px;
        color: #f8fafc;
        border: 1px solid rgba(94, 234, 212, 0.28);
        box-shadow: 0 16px 36px rgba(0, 0, 0, 0.35);
        margin-bottom: 20px;
    }

    .hero-pill {
        display: inline-block;
        background: rgba(20, 184, 166, 0.22);
        border: 1px solid rgba(94, 234, 212, 0.45);
        color: #99f6e4;
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.4px;
        margin-bottom: 10px;
    }

    .hero-card h1 {
        color: #ffffff !important;
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 8px 0;
        line-height: 1.25;
    }

    .hero-card p {
        color: #cbd5e1;
        margin: 0;
        font-size: 0.96rem;
        font-weight: 300;
    }

    .glass-card {
        background: rgba(13, 27, 46, 0.78);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 18px;
        padding: 20px 22px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
        margin-bottom: 18px;
    }

    .aqi-banner {
        padding: 16px 20px;
        border-radius: 16px;
        border-left: 6px solid;
        margin: 14px 0 20px 0;
        backdrop-filter: blur(8px);
    }

    .aqi-title {
        font-size: 1.04rem;
        font-weight: 700;
        margin-bottom: 4px;
    }

    .aqi-desc {
        font-size: 0.92rem;
        line-height: 1.5;
        opacity: 0.95;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(19, 39, 65, 0.88) 0%, rgba(11, 24, 42, 0.92) 100%);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-top: 3px solid #2dd4bf;
        padding: 14px 16px;
        border-radius: 16px;
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.22);
    }

    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
    }

    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0ea5e9 0%, #14b8a6 100%);
        color: #04101c;
        border: none;
        border-radius: 12px;
        height: 3rem;
        font-size: 1rem;
        font-weight: 700;
        box-shadow: 0 8px 22px rgba(20, 184, 166, 0.28);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }

    .stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 26px rgba(14, 165, 233, 0.38);
    }

    .stButton > button:not([kind="primary"]) {
        border-radius: 11px;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: rgba(18, 37, 61, 0.85);
        color: #e2e8f0;
        font-weight: 500;
    }

    .stButton > button:not([kind="primary"]):hover {
        border-color: #2dd4bf;
        color: #99f6e4;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(11, 24, 42, 0.75);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.18);
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 8px 16px;
        font-weight: 600;
        color: #94a3b8;
    }

    .stTabs [aria-selected="true"] {
        background: rgba(20, 184, 166, 0.2) !important;
        color: #5eead4 !important;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #071426 0%, #0a1f33 60%, #07222b 100%);
        border-right: 1px solid rgba(94, 234, 212, 0.16);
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
            "ดีมาก (อากาศสะอาดสดชื่น)",
            "linear-gradient(90deg, rgba(16, 185, 129, 0.22) 0%, rgba(6, 95, 70, 0.25) 100%)",
            "#6ee7b7", "#10b981",
            "ค่าฝุ่นอยู่ในระดับต่ำมาก เหมาะสำหรับกิจกรรมกลางแจ้งและการพักผ่อน"
        )
    elif val <= 25.0:
        return (
            "ดี (คุณภาพอากาศดี)",
            "linear-gradient(90deg, rgba(34, 197, 94, 0.22) 0%, rgba(22, 101, 52, 0.25) 100%)",
            "#86efac", "#22c55e",
            "คุณภาพอากาศอยู่ในเกณฑ์ดี สามารถทำกิจกรรมกลางแจ้งได้ตามปกติ"
        )
    elif val <= 37.5:
        return (
            "ปานกลาง (เริ่มมีผลต่อกลุ่มที่ควรระวัง)",
            "linear-gradient(90deg, rgba(234, 179, 8, 0.22) 0%, rgba(133, 77, 14, 0.25) 100%)",
            "#fde047", "#eab308",
            "ประชาชนทั่วไปใช้ชีวิตได้ตามปกติ ผู้ที่ต้องดูแลสุขภาพเป็นพิเศษควรสังเกตอาการ"
        )
    elif val <= 75.0:
        return (
            "เริ่มมีผลกระทบต่อสุขภาพ",
            "linear-gradient(90deg, rgba(249, 115, 22, 0.24) 0%, rgba(154, 52, 18, 0.28) 100%)",
            "#fdba74", "#f97316",
            "ควรลดกิจกรรมกลางแจ้งที่ใช้แรงมาก และสวมหน้ากากป้องกันฝุ่นเมื่อออกนอกอาคาร"
        )
    else:
        return (
            "มีผลกระทบต่อสุขภาพ",
            "linear-gradient(90deg, rgba(239, 68, 68, 0.24) 0%, rgba(153, 27, 27, 0.28) 100%)",
            "#fca5a5", "#ef4444",
            "ควรหลีกเลี่ยงกิจกรรมกลางแจ้ง ปิดประตูหน้าต่าง และติดตามประกาศจากหน่วยงานทางการ"
        )

def generate_random_seq(mode, n_points):
    rng = np.random.default_rng()
    if mode == "อากาศดีสดใส (12–20)":
        base = rng.uniform(12.0, 20.0, size=n_points)
    elif mode == "ระดับปานกลาง (26–42)":
        base = rng.uniform(26.0, 42.0, size=n_points)
    else:
        base = np.linspace(46.0, 74.0, n_points) + rng.normal(0, 3.8, size=n_points)
    return np.clip(base, 5.0, 150.0)

bkk_df = load_bkk_pm25()

if "current_window" not in st.session_state:
    if bkk_df is not None and len(bkk_df) >= look_back:
        st.session_state.current_window = bkk_df["pm25"].tail(look_back).to_numpy(dtype=np.float32)
        st.session_state.source_label = f"ข้อมูลจริงล่าสุดจาก bangkok-air-quality.csv ({bkk_df['date'].iloc[-look_back]} ถึง {bkk_df['date'].iloc[-1]})"
    else:
        st.session_state.current_window = generate_random_seq("ระดับปานกลาง (26–42)", look_back).astype(np.float32)
        st.session_state.source_label = "ชุดข้อมูลจำลองเริ่มต้น"

# --- 4. แถบด้านข้าง (Sidebar) ---
with st.sidebar:
    st.markdown("## 🌊 ศูนย์ควบคุมข้อมูล")
    st.caption("กดเลือกช่วงข้อมูลจริงหรือสุ่มชุดข้อมูลได้ทันทีโดยไม่ต้องพิมพ์ตัวเลข")

    if bkk_df is not None and len(bkk_df) >= look_back:
        max_start = len(bkk_df) - look_back
        start_idx = st.slider("ช่วงเวลาในชุดข้อมูลจริง", min_value=0, max_value=max_start, value=max_start)
        if st.button("📥 ดึงช่วงเวลานี้จากข้อมูลจริง", use_container_width=True):
            sub = bkk_df.iloc[start_idx : start_idx + look_back]
            st.session_state.current_window = sub["pm25"].to_numpy(dtype=np.float32)
            st.session_state.source_label = f"ชุดข้อมูลจริง ({sub['date'].iloc[0]} ถึง {sub['date'].iloc[-1]})"
            st.session_state.pop("auto_pred", None)
            st.rerun()

    st.markdown("---")
    rand_mode = st.selectbox(
        "โหมดสุ่มชุดข้อมูลตามสถานการณ์",
        ["อากาศดีสดใส (12–20)", "ระดับปานกลาง (26–42)", "แนวโน้มฝุ่นสูง (46–74)"]
    )
    if st.button("🎲 สุ่มชุดข้อมูลใหม่", use_container_width=True):
        st.session_state.current_window = generate_random_seq(rand_mode, look_back).astype(np.float32)
        st.session_state.source_label = f"สุ่มอัตโนมัติ • {rand_mode}"
        st.session_state.pop("auto_pred", None)
        st.rerun()

    st.markdown("---")
    st.markdown("### 🧩 รายละเอียดโมเดล")
    st.markdown(
        f"""
        <div style="background:rgba(15,31,52,0.85); border:1px solid rgba(94,234,212,0.2); border-radius:12px; padding:12px 14px; font-size:0.9rem; line-height:1.7;">
            <div>• <b>Window:</b> {look_back} จุด</div>
            <div>• <b>ช่วงสเกล Train:</b> {data_min:.1f} – {data_max:.1f}</div>
            <div>• <b>Dataset:</b> bangkok-air-quality.csv</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# --- 5. ส่วนหัวหลัก (Hero Banner) ---
st.markdown("""
<div class="hero-card">
    <div class="hero-pill">DEEP OCEAN & TEAL • SEQUENTIAL LEARNING</div>
    <h1>🌊 PM2.5 Sequential Forecasting Studio</h1>
    <p>แดชบอร์ดพยากรณ์ค่าฝุ่น PM2.5 ล่วงหน้า 1 ก้าวเวลา ด้วยโมเดล Sequential Deep Learning พร้อมแสดงแนวโน้มและระดับคุณภาพอากาศ</p>
</div>
""", unsafe_allow_html=True)

# --- 6. แท็บเนื้อหา ---
tab1, tab2, tab3 = st.tabs([
    "📈 พยากรณ์และกราฟแนวโน้ม",
    "📊 ตารางและสถิติข้อมูล",
    "🛡️ Responsible AI & ข้อจำกัด"
])

with tab1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    top_l, top_r = st.columns([2.4, 1], vertical_alignment="center")
    with top_l:
        st.caption(f"**แหล่งข้อมูลที่กำลังใช้งาน:** {st.session_state.source_label}")
    with top_r:
        run_btn = st.button("✨ พยากรณ์ค่าถัดไป", type="primary", use_container_width=True)

    window = np.asarray(st.session_state.current_window, dtype=np.float32)
    if run_btn or "auto_pred" not in st.session_state:
        scaled_window = transform_vals(window).reshape(1, look_back, 1)
        pred_scaled = model.predict(scaled_window, verbose=0)[0, 0]
        st.session_state.auto_pred = max(0.0, float(inverse_vals(pred_scaled)))

    pred_pm25 = float(st.session_state.auto_pred)
    latest_val = float(window[-1])
    delta_val = pred_pm25 - latest_val

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ค่าล่าสุด (t)", f"{latest_val:.2f}")
    m2.metric("พยากรณ์ถัดไป (t+1)", f"{pred_pm25:.2f}", delta=f"{delta_val:+.2f}")
    m3.metric("ค่าเฉลี่ยย้อนหลัง", f"{np.mean(window):.2f}")
    m4.metric("ค่าสูงสุดย้อนหลัง", f"{np.max(window):.2f}")

    level_label, bg_grad, txt_col, border_col, advice = classify_pm25(pred_pm25)
    st.markdown(
        f"""
        <div class="aqi-banner" style="background:{bg_grad}; color:{txt_col}; border-left-color:{border_col};">
            <div class="aqi-title">ระดับคุณภาพอากาศที่คาดการณ์: {level_label}</div>
            <div class="aqi-desc">{advice}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --- กราฟโทนมืดเข้ากับธีม Deep Ocean & Teal ---
    fig, ax = plt.subplots(figsize=(10, 4.4))
    fig.patch.set_facecolor("#0b192c")
    ax.set_facecolor("#0f233c")

    x_hist = np.arange(1, look_back + 1)
    ax.axhspan(0, 37.5, color="#14b8a6", alpha=0.06)
    ax.axhspan(37.5, 75.0, color="#f59e0b", alpha=0.07)
    ax.axhline(37.5, color="#facc15", linestyle="--", linewidth=1.1, alpha=0.85, label="เกณฑ์ปานกลาง (37.5)")
    ax.axhline(75.0, color="#fb7185", linestyle="--", linewidth=1.1, alpha=0.85, label="เกณฑ์สูง (75.0)")

    ax.plot(
        x_hist, window,
        marker="o", markersize=6, linewidth=2.4,
        color="#38bdf8", label="Historical PM2.5"
    )
    ax.plot(
        [look_back, look_back + 1],
        [latest_val, pred_pm25],
        marker="o", markersize=7, linewidth=2.4, linestyle="--",
        color="#2dd4bf", label="Predicted Next Step (t+1)"
    )
    ax.scatter([look_back + 1], [pred_pm25], color="#2dd4bf", s=95, zorder=6, edgecolors="#ffffff", linewidth=1.4)
    ax.annotate(
        f"{pred_pm25:.2f}",
        xy=(look_back + 1, pred_pm25),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=10.5,
        fontweight="bold",
        color="#99f6e4",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#082f36", edgecolor="#2dd4bf", lw=1)
    )

    ax.set_title("Historical PM2.5 Sequence & Next-Step Forecast", fontsize=12.5, fontweight="bold", color="#f8fafc", pad=12)
    ax.set_xlabel("Time Step in Sliding Window", fontsize=10, color="#cbd5e1")
    ax.set_ylabel("PM2.5 Concentration", fontsize=10, color="#cbd5e1")
    ax.set_xticks(list(range(1, look_back + 2)))
    ax.tick_params(colors="#cbd5e1")
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#091628",
        edgecolor="rgba(148,163,184,0.25)",
        labelcolor="#e2e8f0",
        fontsize=8.8
    )
    ax.grid(True, linestyle=":", alpha=0.35, color="#64748b")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#334155")
    plt.tight_layout()
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### สถิติและลำดับค่า PM2.5 ที่ใช้พยากรณ์")
    s1, s2, s3 = st.columns(3)
    s1.metric("ค่าต่ำสุด", f"{np.min(window):.2f}")
    s2.metric("ค่ามัธยฐาน", f"{np.median(window):.2f}")
    s3.metric("ส่วนเบี่ยงเบนมาตรฐาน (SD)", f"{np.std(window):.2f}")

    st.markdown("")
    hist_df = pd.DataFrame({
        "ลำดับ": np.arange(1, look_back + 1),
        "ตำแหน่งเวลา": [f"t-{look_back - 1 - i}" if i < look_back - 1 else "t (ล่าสุด)" for i in range(look_back)],
        "ค่า PM2.5": np.round(window, 2)
    })
    st.dataframe(hist_df, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### แหล่งข้อมูล ข้อจำกัด และจริยธรรมการใช้ AI (Responsible AI)")
    st.markdown("""
    - **แหล่งข้อมูลอ้างอิง:** ชุดข้อมูลคุณภาพอากาศของกรุงเทพฯ (`bangkok-air-quality.csv`) จากคลังข้อมูลเปิด `prasertcbs/basic-dataset` บน GitHub
    - **ข้อจำกัดของโมเดล:** โมเดลพยากรณ์จากรูปแบบข้อมูลย้อนหลังในอดีต จึงอาจเกิดความคลาดเคลื่อนสูงในช่วงที่ค่าฝุ่นพุ่งสูงกะทันหัน เปลี่ยนฤดูกาล หรือเกิดเหตุการณ์ฉับพลัน และไม่ได้รวมข้อมูลสภาพอากาศแบบเรียลไทม์
    - **แนวทางใช้งานอย่างรับผิดชอบ:** แอปพลิเคชันนี้พัฒนาขึ้นเพื่อการศึกษาและการทดลองเชิงวิศวกรรมข้อมูล ไม่ควรใช้แทนคำเตือนภัยฉุกเฉินหรือคำแนะนำทางการแพทย์ และควรตรวจสอบข้อมูลควบคู่กับประกาศจากหน่วยงานทางการเสมอ
    """)
    st.markdown('</div>', unsafe_allow_html=True)
