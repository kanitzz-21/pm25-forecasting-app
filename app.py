import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="PM2.5 Sequential Forecasting Dashboard",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)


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
    s = (
        pd.to_numeric(df[pm_col], errors="coerce")
        .interpolate(method="linear")
        .bfill()
        .ffill()
        .dropna()
    )
    dates = (
        df["date"].dt.strftime("%Y-%m-%d").tolist()
        if "date" in df.columns
        else [str(i) for i in range(len(s))]
    )
    return pd.DataFrame({"date": dates[: len(s)], "pm25": s.values})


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


def forecast_multistep(window_1d, steps):
    cur = np.asarray(window_1d, dtype=np.float32).copy()
    preds = []
    for _ in range(steps):
        scaled_in = transform_vals(cur[-look_back:]).reshape(1, look_back, 1)
        pred_scaled = model.predict(scaled_in, verbose=0)[0, 0]
        pred_val = max(0.0, float(inverse_vals(pred_scaled)))
        preds.append(pred_val)
        cur = np.append(cur, np.float32(pred_val))
    return np.array(preds, dtype=np.float32)


def show_pm25_status(val):
    if val <= 15.0:
        st.success(f"คุณภาพอากาศที่คาดการณ์ (t+1): ดีมาก ({val:.2f}) — อากาศสะอาด สามารถทำกิจกรรมกลางแจ้งได้ตามปกติ")
    elif val <= 25.0:
        st.success(f"คุณภาพอากาศที่คาดการณ์ (t+1): ดี ({val:.2f}) — คุณภาพอากาศดี สามารถทำกิจกรรมกลางแจ้งได้ตามปกติ")
    elif val <= 37.5:
        st.info(f"คุณภาพอากาศที่คาดการณ์ (t+1): ปานกลาง ({val:.2f}) — ผู้ที่ต้องดูแลสุขภาพเป็นพิเศษควรสังเกตอาการผิดปกติ")
    elif val <= 75.0:
        st.warning(f"คุณภาพอากาศที่คาดการณ์ (t+1): เริ่มมีผลกระทบต่อสุขภาพ ({val:.2f}) — ควรลดกิจกรรมกลางแจ้งที่ใช้แรงมากและสวมหน้ากาก")
    else:
        st.error(f"คุณภาพอากาศที่คาดการณ์ (t+1): มีผลกระทบต่อสุขภาพ ({val:.2f}) — ควรหลีกเลี่ยงกิจกรรมกลางแจ้งและติดตามประกาศทางการ")


def generate_random_seq(mode, n_points):
    rng = np.random.default_rng()
    if mode == "อากาศดี (12-20)":
        base = rng.uniform(12.0, 20.0, size=n_points)
    elif mode == "ปานกลาง (26-42)":
        base = rng.uniform(26.0, 42.0, size=n_points)
    else:
        base = np.linspace(45.0, 72.0, n_points) + rng.normal(0, 3.5, size=n_points)
    return np.clip(base, 5.0, 150.0)


bkk_df = load_bkk_pm25()

if "current_window" not in st.session_state:
    if bkk_df is not None and len(bkk_df) >= look_back:
        st.session_state.current_window = (
            bkk_df["pm25"].tail(look_back).to_numpy(dtype=np.float32)
        )
        st.session_state.source_label = (
            f"ข้อมูลจริงจาก bangkok-air-quality.csv "
            f"({bkk_df['date'].iloc[-look_back]} ถึง {bkk_df['date'].iloc[-1]})"
        )
    else:
        st.session_state.current_window = generate_random_seq("ปานกลาง (26-42)", look_back).astype(np.float32)
        st.session_state.source_label = "ข้อมูลสุ่มเริ่มต้น"

with st.sidebar:
    st.markdown("### 🎛️ ตั้งค่าข้อมูลและการพยากรณ์")
    horizon = st.slider("จำนวนก้าวที่พยากรณ์ล่วงหน้า", min_value=1, max_value=5, value=1)

    st.divider()
    if bkk_df is not None and len(bkk_df) >= look_back:
        max_start = len(bkk_df) - look_back
        start_idx = st.slider("ช่วงเวลาในชุดข้อมูลจริง", 0, max_start, max_start)
        if st.button("📥 ดึงช่วงเวลานี้จากข้อมูลจริง", use_container_width=True):
            sub = bkk_df.iloc[start_idx : start_idx + look_back]
            st.session_state.current_window = sub["pm25"].to_numpy(dtype=np.float32)
            st.session_state.source_label = f"ข้อมูลจริง ({sub['date'].iloc[0]} ถึง {sub['date'].iloc[-1]})"
            st.session_state.pop("pred_arr", None)
            st.rerun()

    st.divider()
    rand_mode = st.selectbox("โหมดสุ่มตัวเลข", ["อากาศดี (12-20)", "ปานกลาง (26-42)", "ฝุ่นสูง (45-72)"])
    if st.button("🎲 สุ่มชุดข้อมูลใหม่", use_container_width=True):
        st.session_state.current_window = generate_random_seq(rand_mode, look_back).astype(np.float32)
        st.session_state.source_label = f"สุ่มอัตโนมัติ ({rand_mode})"
        st.session_state.pop("pred_arr", None)
        st.rerun()

    st.divider()
    st.write(f"**Window (look_back):** {look_back} จุด")
    st.write(f"**ช่วงสเกล Train:** {data_min:.1f} - {data_max:.1f}")
    st.write("**Dataset:** `bangkok-air-quality.csv`")

st.title("🌫️ PM2.5 Sequential Forecasting Dashboard")
st.caption("ระบบพยากรณ์ค่าฝุ่น PM2.5 เชิงลำดับเวลา ด้วยโมเดล Sequential Deep Learning")

tab1, tab2, tab3 = st.tabs([
    "📈 พยากรณ์และกราฟ",
    "📋 ตารางและดาวน์โหลด",
    "🛡️ Responsible AI & ข้อจำกัด",
])

window = np.asarray(st.session_state.current_window, dtype=np.float32)
cache_key = f"{len(window)}_{horizon}_{float(np.sum(window)):.4f}"

if st.session_state.get("pred_key") != cache_key:
    st.session_state.pred_arr = forecast_multistep(window, horizon)
    st.session_state.pred_key = cache_key

pred_arr = np.asarray(st.session_state.pred_arr, dtype=np.float32)
pred_t1 = float(pred_arr[0])
latest_val = float(window[-1])
delta_val = pred_t1 - latest_val

with tab1:
    with st.container(border=True):
        c_info, c_btn = st.columns([3, 1], vertical_alignment="center")
        with c_info:
            st.markdown(f"**แหล่งข้อมูลปัจจุบัน:** {st.session_state.source_label}")
            st.caption(f"ใช้ข้อมูลย้อนหลัง {look_back} จุด เพื่อพยากรณ์ล่วงหน้า {horizon} ก้าวเวลา")
        with c_btn:
            if st.button("🚀 คำนวณพยากรณ์ใหม่", type="primary", use_container_width=True):
                st.session_state.pred_arr = forecast_multistep(window, horizon)
                st.session_state.pred_key = cache_key

    with st.container(border=True):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("ค่าล่าสุด (t)", f"{latest_val:.2f}")
        m2.metric("พยากรณ์ถัดไป (t+1)", f"{pred_t1:.2f}", delta=f"{delta_val:+.2f}")
        m3.metric("ค่าเฉลี่ยย้อนหลัง", f"{np.mean(window):.2f}")
        m4.metric("ค่าสูงสุดย้อนหลัง", f"{np.max(window):.2f}")

        if horizon > 1:
            st.caption("ค่าพยากรณ์ต่อเนื่อง: " + " → ".join([f"t+{i+1}: {v:.2f}" for i, v in enumerate(pred_arr)]))

        st.markdown("")
        show_pm25_status(pred_t1)

    g_left, g_right = st.columns([1.45, 1], gap="medium")

    with g_left:
        with st.container(border=True):
            y_upper = max(85.0, float(np.max(window)) * 1.15, float(np.max(pred_arr)) * 1.15)
            fig, ax = plt.subplots(figsize=(7.8, 3.6))
            fig.patch.set_facecolor("#ffffff")
            ax.set_facecolor("#ffffff")

            ax.axhspan(0, 37.5, color="#dcfce7", alpha=0.45, label="<= 37.5")
            ax.axhspan(37.5, 75.0, color="#fef9c3", alpha=0.55, label="37.5-75.0")
            ax.axhspan(75.0, y_upper, color="#fee2e2", alpha=0.50, label="> 75.0")

            ax.axhline(37.5, color="#ca8a04", linestyle="--", linewidth=1.0)
            ax.axhline(75.0, color="#dc2626", linestyle="--", linewidth=1.0)

            x_hist = np.arange(1, look_back + 1)
            x_pred = np.arange(look_back + 1, look_back + horizon + 1)

            ax.plot(x_hist, window, marker="o", markersize=5, linewidth=2.0, color="#1d4ed8", label="Historical")
            ax.plot(
                np.concatenate(([look_back], x_pred)),
                np.concatenate(([latest_val], pred_arr)),
                marker="o", markersize=5.5, linewidth=2.0, linestyle="--", color="#e11d48", label="Forecast"
            )

            ax.annotate(
                f"t+1: {pred_t1:.2f}",
                xy=(look_back + 1, pred_t1),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                fontweight="bold",
                color="#9f1239",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#fff1f2", edgecolor="#fda4af", lw=0.8),
            )

            ax.set_ylim(0, y_upper)
            ax.set_xlim(0.5, look_back + horizon + 0.6)
            ax.set_xticks(list(range(1, look_back + horizon + 1)))
            ax.tick_params(axis="both", labelsize=8)
            ax.set_title("Historical & Multi-Step Forecast", fontsize=10.5, fontweight="bold", pad=8)
            ax.set_xlabel("Time Step", fontsize=8.5)
            ax.set_ylabel("PM2.5", fontsize=8.5)
            ax.grid(True, linestyle=":", alpha=0.45, color="#94a3b8")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(loc="upper left", ncol=3, fontsize=7.2, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")
            plt.tight_layout()
            st.pyplot(fig)

    with g_right:
        with st.container(border=True):
            fig2, ax2 = plt.subplots(figsize=(5.5, 3.6))
            fig2.patch.set_facecolor("#ffffff")
            ax2.set_facecolor("#ffffff")

            x_idx = np.arange(1, look_back + 1)
            bar_colors = ["#93c5fd" if i < look_back - 1 else "#2563eb" for i in range(look_back)]
            ax2.bar(x_idx, window, color=bar_colors, width=0.65)
            ax2.axhline(37.5, color="#ca8a04", linestyle="--", linewidth=1.0)
            ax2.axhline(75.0, color="#dc2626", linestyle="--", linewidth=1.0)

            ax2.set_title("Input Window Bars", fontsize=10.5, fontweight="bold", pad=8)
            ax2.set_xlabel("Window Step", fontsize=8.5)
            ax2.set_ylabel("PM2.5", fontsize=8.5)
            ax2.tick_params(axis="both", labelsize=8)
            ax2.grid(True, axis="y", linestyle=":", alpha=0.45, color="#94a3b8")
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig2)

with tab2:
    with st.container(border=True):
        s1, s2, s3 = st.columns(3)
        s1.metric("ค่าต่ำสุดในหน้าต่าง", f"{np.min(window):.2f}")
        s2.metric("ค่ามัธยฐาน", f"{np.median(window):.2f}")
        s3.metric("ส่วนเบี่ยงเบนมาตรฐาน (SD)", f"{np.std(window):.2f}")

        st.markdown("")
        hist_df = pd.DataFrame({
            "ลำดับ": np.arange(1, look_back + 1),
            "ตำแหน่งเวลา": [f"t-{look_back - 1 - i}" if i < look_back - 1 else "t (ล่าสุด)" for i in range(look_back)],
            "ค่า PM2.5": np.round(window, 2),
        })
        pred_df = pd.DataFrame({
            "ลำดับ": np.arange(look_back + 1, look_back + horizon + 1),
            "ตำแหน่งเวลา": [f"t+{i+1} (พยากรณ์)" for i in range(horizon)],
            "ค่า PM2.5": np.round(pred_arr, 2),
        })
        combined_df = pd.concat([hist_df, pred_df], ignore_index=True)

        st.dataframe(combined_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ ดาวน์โหลดตารางผลลัพธ์ (CSV)",
            data=combined_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="pm25_forecast_result.csv",
            mime="text/csv",
        )

with tab3:
    with st.container(border=True):
        st.markdown("#### แหล่งข้อมูล ข้อจำกัด และจริยธรรมการใช้ AI (Responsible AI)")
        st.markdown("""
        * **แหล่งข้อมูล:** `bangkok-air-quality.csv` จาก `prasertcbs/basic-dataset` บน GitHub
        * **ข้อจำกัดของโมเดล:** โมเดลพยากรณ์จากลำดับค่าในอดีต จึงอาจเกิดความคลาดเคลื่อนสูงในช่วงที่ค่าฝุ่นพุ่งสูงกะทันหัน เปลี่ยนฤดูกาล หรือเกิดเหตุการณ์ฉับพลัน และไม่ได้รวมข้อมูลสภาพอากาศแบบเรียลไทม์
        * **แนวทางการใช้งานอย่างรับผิดชอบ:** ใช้เพื่อการศึกษาและการทดลองเบื้องต้นเท่านั้น ไม่ใช้แทนคำเตือนฉุกเฉินหรือคำแนะนำทางการแพทย์ ควรตรวจสอบควบคู่กับประกาศจากหน่วยงานทางการเสมอ
        """)
