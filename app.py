import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

# ══════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Data Cleaning Pipeline",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════
#  GLOBAL STYLE
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=Fira+Code:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background: #09090f;
    color: #e8e6f0;
}
section[data-testid="stSidebar"] {
    background: #0e0e1a !important;
    border-right: 1px solid #1e1e35;
}
section[data-testid="stSidebar"] * { color: #c8c5d8 !important; }
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #ffffff !important; font-weight: 800; }
.main .block-container { background: #09090f; padding-top: 2rem; }

.step-pill {
    display: inline-block;
    background: #1a1a2e; border: 1px solid #2e2e55; border-radius: 2px;
    padding: 3px 10px; font-family: 'Fira Code', monospace; font-size: 10px;
    letter-spacing: 0.15em; color: #7b6fff; text-transform: uppercase; margin-bottom: 6px;
}
.section-heading {
    font-size: 26px; font-weight: 800; letter-spacing: -0.03em;
    color: #f5f3ff; margin: 0 0 20px; line-height: 1;
}
.metric-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 10px; margin-bottom: 28px;
}
.metric-card {
    background: #111122; border: 1px solid #1e1e38; border-radius: 6px; padding: 16px 18px;
}
.metric-card .val {
    font-size: 28px; font-weight: 800; color: #ffffff;
    font-family: 'Fira Code', monospace; line-height: 1; margin-bottom: 4px;
}
.metric-card .lbl { font-size: 11px; color: #6b6884; letter-spacing: 0.08em; text-transform: uppercase; }
.metric-card.accent { border-color: #7b6fff44; }
.metric-card.accent .val { color: #a89fff; }
.metric-card.warn   { border-color: #ff6b3544; }
.metric-card.warn   .val { color: #ff8c5a; }
.metric-card.ok     { border-color: #39d98a44; }
.metric-card.ok     .val { color: #39d98a; }

.fancy-hr {
    border: none; height: 1px;
    background: linear-gradient(90deg, transparent, #2a2a4a 30%, #2a2a4a 70%, transparent);
    margin: 32px 0;
}
.stTabs [data-baseweb="tab-list"] {
    background: #0e0e1a; border-radius: 6px 6px 0 0; gap: 0; border-bottom: 1px solid #1e1e38;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Syne', sans-serif; font-size: 12px; font-weight: 700;
    letter-spacing: 0.08em; text-transform: uppercase; color: #5a5875 !important;
    padding: 10px 20px; border-radius: 0; border-bottom: 2px solid transparent;
}
.stTabs [aria-selected="true"] {
    color: #a89fff !important; border-bottom: 2px solid #7b6fff !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background: #0e0e1a; border: 1px solid #1e1e38; border-top: none;
    border-radius: 0 0 6px 6px; padding: 24px;
}
.stButton > button {
    background: #7b6fff; color: #ffffff; border: none; border-radius: 4px;
    font-family: 'Syne', sans-serif; font-weight: 700; font-size: 13px;
    letter-spacing: 0.06em; padding: 10px 24px; transition: background 0.2s, transform 0.1s;
}
.stButton > button:hover  { background: #9585ff; }
.stButton > button:active { transform: scale(0.98); }
.stDownloadButton > button {
    background: #111122; color: #a89fff; border: 1px solid #7b6fff55;
    border-radius: 4px; font-family: 'Fira Code', monospace; font-size: 12px;
}
.stDownloadButton > button:hover { background: #1a1a2e; border-color: #7b6fff; }
div[data-baseweb="select"] > div {
    background: #111122 !important; border-color: #2a2a4a !important; color: #e8e6f0 !important;
}
details { border: 1px solid #1e1e38 !important; border-radius: 6px; background: #0e0e1a; }
details summary { color: #8884aa !important; font-size: 13px; font-weight: 700; padding: 10px 14px; }
.info-box {
    background: #111128; border-left: 3px solid #7b6fff; border-radius: 0 6px 6px 0;
    padding: 12px 16px; font-size: 13px; color: #9990cc; margin: 12px 0;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
#  PLOT THEME
# ══════════════════════════════════════════════════════════════════
MAT_BG   = "#09090f"
MAT_SURF = "#111122"
MAT_LINE = "#1e1e38"
MAT_TEXT = "#c8c5d8"
MAT_ACC  = "#7b6fff"
MAT_WARN = "#ff8c5a"
MAT_OK   = "#39d98a"

def mpl_style():
    plt.rcParams.update({
        "figure.facecolor": MAT_BG,  "axes.facecolor":  MAT_SURF,
        "axes.edgecolor":   MAT_LINE, "axes.labelcolor": MAT_TEXT,
        "axes.titlecolor":  "#ffffff","xtick.color":     MAT_TEXT,
        "ytick.color":      MAT_TEXT, "grid.color":      MAT_LINE,
        "grid.linewidth":   0.5,      "text.color":      MAT_TEXT,
        "font.family":      "monospace",
        "axes.titlesize":   11,       "axes.labelsize":  9,
        "xtick.labelsize":  8,        "ytick.labelsize": 8,
    })

# ══════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════
def load_file(f):
    n = f.name.lower()
    if   n.endswith(".csv"):               return pd.read_csv(f)
    elif n.endswith((".xlsx", ".xls")):    return pd.read_excel(f)
    elif n.endswith(".json"):              return pd.read_json(f)
    elif n.endswith(".parquet"):           return pd.read_parquet(f)
    else: st.error("Unsupported file type."); return None

def make_demo():
    np.random.seed(7)
    n = 200
    df = pd.DataFrame({
        "age":        np.concatenate([np.random.normal(35, 10, n-5), [120, -3, 99, 150, -10]]),
        "salary":     np.concatenate([np.random.normal(60000, 15000, n-4), [5, 999999, -1000, 800000]]),
        "score":      np.random.uniform(0, 100, n),
        "experience": np.random.randint(0, 30, n).astype(float),
        "department": np.random.choice(["Engineering","Marketing","HR","Finance","  engineering","MARKETING"], n),
        "city":       np.random.choice(["Karachi","Lahore","Islamabad","Quetta", None], n),
        "hired":      pd.date_range("2010-01-01", periods=n, freq="W").astype(str),
        "active":     np.random.choice([True, False, None], n),
    })
    for col in ["age","salary","score","experience"]:
        idx = np.random.choice(n, 18, replace=False)
        df.loc[idx, col] = np.nan
    df.loc[np.random.choice(n, 10, replace=False), "department"] = None
    df = pd.concat([df, df.iloc[:8]], ignore_index=True)
    return df

def df_to_csv(df): return df.to_csv(index=False).encode()

def metric_html(cards):
    items = "".join(
        f'<div class="metric-card {s}"><div class="val">{v}</div><div class="lbl">{l}</div></div>'
        for v, l, s in cards
    )
    return f'<div class="metric-grid">{items}</div>'

# ══════════════════════════════════════════════════════════════════
#  SESSION STATE
# ══════════════════════════════════════════════════════════════════
for k, default in [("df", None), ("df_clean", None), ("step", 0)]:
    if k not in st.session_state:
        st.session_state[k] = default

# ══════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⬡ Pipeline")
    st.markdown("---")
    uploaded = st.file_uploader("Upload CSV / Excel / JSON / Parquet",
                                type=["csv","xlsx","xls","json","parquet"],
                                label_visibility="collapsed")
    if uploaded:
        df = load_file(uploaded)
        if df is not None:
            st.session_state.df = df
            st.session_state.df_clean = df.copy()
            st.session_state.step = 1

    if st.button("⬡  Use demo dataset", use_container_width=True):
        df = make_demo()
        st.session_state.df = df
        st.session_state.df_clean = df.copy()
        st.session_state.step = 1

    if st.session_state.df is not None:
        st.markdown("---")
        st.markdown("### Navigate")
        STEPS = {1:"① Data Info", 2:"② Statistics", 3:"③ Missing & Duplicates",
                 4:"④ Outliers", 5:"⑤ Correlation"}
        for num, label in STEPS.items():
            if st.button(label, use_container_width=True, key=f"nav_{num}",
                         type="primary" if st.session_state.step == num else "secondary"):
                st.session_state.step = num
        st.markdown("---")
        st.markdown("### Export")
        if st.session_state.df_clean is not None:
            st.download_button("⬇ Download cleaned CSV",
                               data=df_to_csv(st.session_state.df_clean),
                               file_name="cleaned.csv", mime="text/csv",
                               use_container_width=True)

# ══════════════════════════════════════════════════════════════════
#  LANDING PAGE
# ══════════════════════════════════════════════════════════════════
if st.session_state.df is None:
    st.markdown("""
    <div style="max-width:560px;margin:80px auto;text-align:center;">
      <div style="font-family:'Fira Code',monospace;font-size:11px;color:#4a4865;
                  letter-spacing:0.2em;text-transform:uppercase;margin-bottom:16px;">
        Data Cleaning Pipeline
      </div>
      <div style="font-size:50px;font-weight:800;letter-spacing:-0.04em;
                  color:#f5f3ff;line-height:1.05;margin-bottom:20px;">
        Clean.<br>Diagnose.<br>Understand.
      </div>
      <div style="font-size:15px;color:#6b6884;margin-bottom:36px;line-height:1.8;">
        Upload a CSV, Excel, JSON or Parquet file<br>
        — or try the built-in demo dataset.
      </div>
      <div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap;">
        <span style="background:#1a1535;color:#a89fff;border:1px solid #3a3065;border-radius:2px;
                     padding:3px 10px;font-family:'Fira Code',monospace;font-size:10px;
                     letter-spacing:0.1em;">① Data Info</span>
        <span style="background:#1a1535;color:#a89fff;border:1px solid #3a3065;border-radius:2px;
                     padding:3px 10px;font-family:'Fira Code',monospace;font-size:10px;
                     letter-spacing:0.1em;">② Statistics</span>
        <span style="background:#1a1535;color:#a89fff;border:1px solid #3a3065;border-radius:2px;
                     padding:3px 10px;font-family:'Fira Code',monospace;font-size:10px;
                     letter-spacing:0.1em;">③ Missing & Dupes</span>
        <span style="background:#1a1535;color:#a89fff;border:1px solid #3a3065;border-radius:2px;
                     padding:3px 10px;font-family:'Fira Code',monospace;font-size:10px;
                     letter-spacing:0.1em;">④ Outliers</span>
        <span style="background:#1a1535;color:#a89fff;border:1px solid #3a3065;border-radius:2px;
                     padding:3px 10px;font-family:'Fira Code',monospace;font-size:10px;
                     letter-spacing:0.1em;">⑤ Correlation</span>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════
#  DATA LOADED — shared references
# ══════════════════════════════════════════════════════════════════
df       = st.session_state.df
df_clean = st.session_state.df_clean
step     = st.session_state.step
mpl_style()

STEP_NAMES = {1:"Data Info", 2:"Statistics", 3:"Missing & Duplicates",
              4:"Outliers", 5:"Correlation"}
st.markdown(
    f'<div class="step-pill">step {step} / 5 — {STEP_NAMES.get(step,"")}</div>',
    unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
#  STEP 1 — DATA INFO
# ══════════════════════════════════════════════════════════════════
if step == 1:
    st.markdown('<div class="section-heading">Data Info</div>', unsafe_allow_html=True)

    mem = df.memory_usage(deep=True).sum()
    mem_str = f"{mem/1024:.1f} KB" if mem < 1024**2 else f"{mem/1024**2:.2f} MB"
    n_num  = df.select_dtypes(include="number").shape[1]
    n_obj  = df.select_dtypes(include="object").shape[1]
    n_other= df.shape[1] - n_num - n_obj

    st.markdown(metric_html([
        (f"{df.shape[0]:,}", "Rows",         "accent"),
        (f"{df.shape[1]}",   "Columns",      "accent"),
        (f"{n_num}",         "Numeric cols", "ok"),
        (f"{n_obj}",         "Text cols",    ""),
        (f"{n_other}",       "Other cols",   ""),
        (mem_str,            "Memory",       ""),
    ]), unsafe_allow_html=True)

    tab_prev, tab_dtypes, tab_charts = st.tabs(["Preview", "Column Types", "Shape Charts"])

    with tab_prev:
        rows = st.slider("Rows to preview", 5, min(200, len(df)), 10)
        st.dataframe(df.head(rows), use_container_width=True)

    with tab_dtypes:
        dtype_df = pd.DataFrame({
            "Column":   df.dtypes.index,
            "Dtype":    df.dtypes.astype(str).values,
            "Non-Null": df.count().values,
            "Null":     df.isnull().sum().values,
            "Unique":   [df[c].nunique() for c in df.columns],
            "Sample":   [str(df[c].dropna().iloc[0]) if df[c].count() > 0 else "—"
                         for c in df.columns],
        })
        st.dataframe(dtype_df, use_container_width=True)

    with tab_charts:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        # dtype pie
        dcounts = df.dtypes.astype(str).value_counts()
        colors  = [MAT_ACC, MAT_OK, MAT_WARN, "#c084fc", "#38bdf8"][:len(dcounts)]
        axes[0].pie(dcounts.values, labels=dcounts.index, colors=colors,
                    startangle=90, wedgeprops={"linewidth":1.5,"edgecolor":MAT_BG},
                    textprops={"color":MAT_TEXT,"fontsize":9})
        axes[0].set_title("Dtype Distribution")
        # nulls bar
        null_s = df.isnull().sum().sort_values(ascending=False).head(15)
        axes[1].barh(null_s.index[::-1], null_s.values[::-1], color=MAT_ACC, height=0.6)
        axes[1].set_xlabel("Null count")
        axes[1].set_title("Null Count per Column")
        axes[1].grid(axis="x")
        fig.tight_layout(pad=1.5)
        st.pyplot(fig, use_container_width=True); plt.close(fig)

    st.markdown('<hr class="fancy-hr">', unsafe_allow_html=True)
    if st.button("Next → Statistics"):
        st.session_state.step = 2; st.rerun()

# ══════════════════════════════════════════════════════════════════
#  STEP 2 — STATISTICS
# ══════════════════════════════════════════════════════════════════
elif step == 2:
    st.markdown('<div class="section-heading">Statistics</div>', unsafe_allow_html=True)

    num_df = df.select_dtypes(include="number")
    obj_df = df.select_dtypes(include="object")

    tab_num, tab_cat, tab_dist = st.tabs(["Numeric .describe()", "Categorical", "Distributions"])

    with tab_num:
        if num_df.empty:
            st.info("No numeric columns found.")
        else:
            desc = num_df.describe().T.round(3)
            desc.index.name = "Column"
            st.dataframe(desc, use_container_width=True)

    with tab_cat:
        if obj_df.empty:
            st.info("No categorical columns found.")
        else:
            cat_stats = pd.DataFrame({
                "Column":   obj_df.columns,
                "Count":    [obj_df[c].count()  for c in obj_df.columns],
                "Unique":   [obj_df[c].nunique() for c in obj_df.columns],
                "Top":      [obj_df[c].mode()[0] if not obj_df[c].mode().empty else "—"
                             for c in obj_df.columns],
                "Top Freq": [obj_df[c].value_counts().iloc[0] if obj_df[c].count() > 0 else 0
                             for c in obj_df.columns],
            })
            st.dataframe(cat_stats, use_container_width=True)
            col = st.selectbox("Show value counts for:", obj_df.columns.tolist())
            vc  = obj_df[col].value_counts().head(15)
            fig, ax = plt.subplots(figsize=(8, max(3, len(vc)*0.45)))
            bars = ax.barh(vc.index.astype(str)[::-1], vc.values[::-1],
                           color=MAT_ACC, height=0.65)
            ax.bar_label(bars, padding=4, color=MAT_TEXT, fontsize=8)
            ax.set_xlabel("Count"); ax.set_title(f"Top values — {col}")
            ax.grid(axis="x"); fig.tight_layout()
            st.pyplot(fig, use_container_width=True); plt.close(fig)

    with tab_dist:
        if num_df.empty:
            st.info("No numeric columns.")
        else:
            sel = st.multiselect("Columns to plot", num_df.columns.tolist(),
                                 default=num_df.columns.tolist()[:4])
            if sel:
                n       = len(sel)
                ncols_p = min(n, 3)
                nrows_p = (n + ncols_p - 1) // ncols_p
                fig, axes = plt.subplots(nrows_p, ncols_p,
                                         figsize=(ncols_p*4, nrows_p*3.2), squeeze=False)
                flat = axes.flatten()
                for i, c in enumerate(sel):
                    data = num_df[c].dropna()
                    flat[i].hist(data, bins=30, color=MAT_ACC, edgecolor=MAT_BG,
                                 linewidth=0.5, alpha=0.85)
                    flat[i].axvline(data.mean(),   color=MAT_WARN, lw=1.5, linestyle="--",
                                    label=f"mean {data.mean():.1f}")
                    flat[i].axvline(data.median(), color=MAT_OK,   lw=1.5, linestyle=":",
                                    label=f"med {data.median():.1f}")
                    flat[i].set_title(c); flat[i].legend(fontsize=7); flat[i].grid(axis="y")
                for j in range(i+1, len(flat)): flat[j].set_visible(False)
                fig.tight_layout(pad=1.5)
                st.pyplot(fig, use_container_width=True); plt.close(fig)

    st.markdown('<hr class="fancy-hr">', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("← Back"): st.session_state.step = 1; st.rerun()
    with c2:
        if st.button("Next → Missing & Duplicates"): st.session_state.step = 3; st.rerun()

# ══════════════════════════════════════════════════════════════════
#  STEP 3 — MISSING & DUPLICATES
# ══════════════════════════════════════════════════════════════════
elif step == 3:
    st.markdown('<div class="section-heading">Missing & Duplicate Values</div>',
                unsafe_allow_html=True)

    df_w        = st.session_state.df_clean
    total_cells = df_w.shape[0] * df_w.shape[1]
    n_missing   = int(df_w.isnull().sum().sum())
    n_dupes     = int(df_w.duplicated().sum())

    st.markdown(metric_html([
        (f"{n_missing:,}", "Missing cells",  "warn" if n_missing else "ok"),
        (f"{n_missing/total_cells*100:.1f}%","Missing %","warn" if n_missing else "ok"),
        (f"{n_dupes:,}",  "Duplicate rows", "warn" if n_dupes   else "ok"),
        (f"{df_w.shape[0]:,}", "Total rows", ""),
    ]), unsafe_allow_html=True)

    tab_miss, tab_vis, tab_dupes, tab_fix = st.tabs(
        ["Missing Summary", "Visual", "Duplicate Rows", "Fix & Clean"])

    with tab_miss:
        ms = df_w.isnull().sum().reset_index()
        ms.columns = ["Column","Missing Count"]
        ms["Missing %"] = (ms["Missing Count"] / len(df_w) * 100).round(2)
        ms["Present %"] = (100 - ms["Missing %"]).round(2)
        ms = ms.sort_values("Missing Count", ascending=False).reset_index(drop=True)
        st.dataframe(ms, use_container_width=True)

    with tab_vis:
        ms_s = ms.head(20)
        fig, ax = plt.subplots(figsize=(10, max(4, len(ms_s)*0.45)))
        y = range(len(ms_s))
        ax.barh(list(y), ms_s["Present %"], color=MAT_OK,   height=0.6, label="Present")
        ax.barh(list(y), ms_s["Missing %"], color=MAT_WARN, height=0.6,
                left=ms_s["Present %"], label="Missing")
        ax.set_yticks(list(y)); ax.set_yticklabels(ms_s["Column"])
        ax.set_xlabel("Percentage"); ax.set_title("Present vs Missing per Column")
        ax.legend(loc="lower right", fontsize=8); ax.grid(axis="x")
        fig.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        sample = df_w.isnull().astype(int).head(100)
        if sample.shape[1] > 0:
            fig2, ax2 = plt.subplots(figsize=(min(14, sample.shape[1]*0.9), 4))
            cmap2 = sns.color_palette([MAT_SURF, MAT_WARN], as_cmap=True)
            sns.heatmap(sample.T, ax=ax2, cmap=cmap2, cbar=False,
                        linewidths=0, yticklabels=True, xticklabels=False)
            ax2.set_title("Null Pattern heatmap — first 100 rows (orange = missing)")
            fig2.tight_layout(); st.pyplot(fig2, use_container_width=True); plt.close(fig2)

    with tab_dupes:
        dupes = df_w[df_w.duplicated(keep=False)]
        if dupes.empty:
            st.markdown('<div class="info-box">✓ No duplicate rows detected.</div>',
                        unsafe_allow_html=True)
        else:
            st.warning(f"{n_dupes} duplicate rows found.")
            st.dataframe(dupes.head(50), use_container_width=True)

    with tab_fix:
        st.markdown("#### Handle Missing Values")
        num_cols  = df_w.select_dtypes(include="number").columns.tolist()
        text_cols = df_w.select_dtypes(include="object").columns.tolist()
        c1, c2 = st.columns(2)
        with c1:
            num_strat = st.selectbox("Numeric NaN strategy",
                                     ["Keep as-is","Fill mean","Fill median","Fill 0","Drop rows"])
        with c2:
            txt_strat = st.selectbox("Text NaN strategy",
                                     ["Keep as-is","Fill 'Unknown'","Fill mode","Drop rows"])
        st.markdown("#### Handle Duplicates")
        remove_dupes = st.checkbox("Remove duplicate rows", value=True)

        if st.button("Apply fixes"):
            df_w2 = st.session_state.df_clean.copy()
            msgs  = []
            if num_strat != "Keep as-is":
                for c in num_cols:
                    n = df_w2[c].isnull().sum()
                    if n == 0: continue
                    if   num_strat == "Fill mean":   df_w2[c].fillna(df_w2[c].mean(),   inplace=True)
                    elif num_strat == "Fill median": df_w2[c].fillna(df_w2[c].median(), inplace=True)
                    elif num_strat == "Fill 0":      df_w2[c].fillna(0,                 inplace=True)
                    elif num_strat == "Drop rows":   df_w2.dropna(subset=[c],           inplace=True)
                    msgs.append(f"'{c}': {n} nulls → {num_strat}")
            if txt_strat != "Keep as-is":
                for c in text_cols:
                    n = df_w2[c].isnull().sum()
                    if n == 0: continue
                    fill = (df_w2[c].mode()[0] if txt_strat == "Fill mode"
                            and not df_w2[c].mode().empty else "Unknown")
                    if   txt_strat == "Drop rows": df_w2.dropna(subset=[c], inplace=True)
                    else:                          df_w2[c].fillna(fill, inplace=True)
                    msgs.append(f"'{c}': {n} nulls → {txt_strat}")
            if remove_dupes:
                before = len(df_w2); df_w2.drop_duplicates(inplace=True)
                msgs.append(f"Removed {before - len(df_w2)} duplicate rows")
            st.session_state.df_clean = df_w2
            st.success("✅ Changes applied.")
            for m in msgs:
                st.markdown(f"<small style='color:#6b6884;font-family:monospace'>› {m}</small>",
                            unsafe_allow_html=True)
            st.rerun()

    st.markdown('<hr class="fancy-hr">', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("← Back"): st.session_state.step = 2; st.rerun()
    with c2:
        if st.button("Next → Outliers"): st.session_state.step = 4; st.rerun()

# ══════════════════════════════════════════════════════════════════
#  STEP 4 — OUTLIERS
# ══════════════════════════════════════════════════════════════════
elif step == 4:
    st.markdown('<div class="section-heading">Outliers</div>', unsafe_allow_html=True)

    df_w     = st.session_state.df_clean
    num_cols = df_w.select_dtypes(include="number").columns.tolist()

    if not num_cols:
        st.info("No numeric columns to analyze.")
        st.stop()

    # IQR outlier counts
    out_counts = {}
    for c in num_cols:
        s = df_w[c].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75); iqr = q3 - q1
        out_counts[c] = int(((s < q1-1.5*iqr) | (s > q3+1.5*iqr)).sum())

    total_out = sum(out_counts.values())
    n_affected = len([v for v in out_counts.values() if v > 0])

    st.markdown(metric_html([
        (f"{total_out:,}",   "Total outliers (IQR)", "warn" if total_out else "ok"),
        (f"{n_affected}",    "Affected columns",     "warn" if n_affected else "ok"),
        (f"{len(num_cols)}", "Numeric columns",      ""),
    ]), unsafe_allow_html=True)

    tab_box, tab_detail, tab_fix = st.tabs(["Box Plots", "Distribution Detail", "Fix Outliers"])

    with tab_box:
        sel = st.multiselect("Select columns", num_cols,
                             default=num_cols[:min(4, len(num_cols))], key="box_sel")
        if sel:
            n       = len(sel)
            ncols_p = min(n, 3)
            nrows_p = (n + ncols_p - 1) // ncols_p
            fig, axes = plt.subplots(nrows_p, ncols_p,
                                     figsize=(ncols_p*3.8, nrows_p*3.5), squeeze=False)
            flat = axes.flatten()
            bp   = dict(
                boxprops    =dict(color=MAT_ACC,  linewidth=1.5),
                whiskerprops=dict(color=MAT_LINE, linewidth=1),
                capprops    =dict(color=MAT_LINE, linewidth=1.5),
                medianprops =dict(color=MAT_OK,   linewidth=2),
                flierprops  =dict(marker="o", color=MAT_WARN, markersize=3,
                                  markeredgecolor="none", alpha=0.7),
            )
            for i, c in enumerate(sel):
                flat[i].boxplot(df_w[c].dropna(), vert=True, patch_artist=True,
                                widths=0.45, **bp)
                flat[i].set_facecolor(MAT_SURF)
                flat[i].set_title(f"{c}  ({out_counts[c]} outliers)")
                flat[i].set_xticks([]); flat[i].grid(axis="y")
            for j in range(i+1, len(flat)): flat[j].set_visible(False)
            fig.tight_layout(pad=1.5)
            st.pyplot(fig, use_container_width=True); plt.close(fig)

    with tab_detail:
        col_d = st.selectbox("Column", num_cols, key="out_det")
        data  = df_w[col_d].dropna()
        q1, q3 = data.quantile(0.25), data.quantile(0.75); iqr = q3 - q1
        lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
        is_out = (data < lo) | (data > hi)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        jit = np.random.uniform(-0.2, 0.2, len(data))
        ax1.scatter(jit[~is_out], data[~is_out], color=MAT_OK,   s=6,  alpha=0.5, label="Normal")
        ax1.scatter(jit[ is_out], data[ is_out], color=MAT_WARN, s=18, alpha=0.9, label="Outlier", zorder=5)
        ax1.axhline(lo, color=MAT_ACC, lw=1, linestyle="--", label=f"lo={lo:.1f}")
        ax1.axhline(hi, color=MAT_ACC, lw=1, linestyle=":",  label=f"hi={hi:.1f}")
        ax1.set_title(f"Strip plot — {col_d}"); ax1.set_xticks([])
        ax1.legend(fontsize=7); ax1.grid(axis="y")

        ax2.hist(data[~is_out], bins=30, color=MAT_OK,   alpha=0.75, label="Normal",  edgecolor=MAT_BG)
        ax2.hist(data[ is_out], bins=15, color=MAT_WARN, alpha=0.90, label="Outlier", edgecolor=MAT_BG)
        ax2.set_title(f"Histogram — {col_d}")
        ax2.legend(fontsize=7); ax2.grid(axis="y")
        fig.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        if is_out.any():
            st.markdown(f"**{is_out.sum()} outlier values:**")
            st.dataframe(df_w[is_out][[col_d]], use_container_width=True)

    with tab_fix:
        treat_cols = st.multiselect("Apply to columns", num_cols,
                                    default=[c for c in num_cols if out_counts.get(c,0)>0],
                                    key="fix_cols")
        method = st.selectbox("Method", ["IQR Clip (cap to fence)",
                                         "Z-score Cap (±3 std)",
                                         "Remove outlier rows (IQR)"])
        if st.button("Apply outlier treatment") and treat_cols:
            df_w2 = st.session_state.df_clean.copy()
            msgs  = []
            for c in treat_cols:
                s = df_w2[c].dropna()
                if "IQR" in method and "Clip" in method:
                    q1, q3 = s.quantile(0.25), s.quantile(0.75); iqr = q3-q1
                    lo, hi = q1-1.5*iqr, q3+1.5*iqr
                    n = int(((df_w2[c]<lo)|(df_w2[c]>hi)).sum())
                    df_w2[c] = df_w2[c].clip(lo, hi)
                    msgs.append(f"'{c}': IQR-clipped {n} values")
                elif "Z-score" in method:
                    mean, std = s.mean(), s.std()
                    if std == 0: continue
                    lo2, hi2  = mean-3*std, mean+3*std
                    n = int(((df_w2[c]<lo2)|(df_w2[c]>hi2)).sum())
                    df_w2[c]  = df_w2[c].clip(lo2, hi2)
                    msgs.append(f"'{c}': Z-score capped {n} values")
                elif "Remove" in method:
                    q1, q3 = s.quantile(0.25), s.quantile(0.75); iqr = q3-q1
                    lo, hi = q1-1.5*iqr, q3+1.5*iqr
                    before = len(df_w2)
                    df_w2  = df_w2[(df_w2[c].isnull())|(df_w2[c].between(lo,hi))]
                    msgs.append(f"'{c}': removed {before-len(df_w2)} rows")
            st.session_state.df_clean = df_w2
            st.success("✅ Outlier treatment applied.")
            for m in msgs:
                st.markdown(f"<small style='color:#6b6884;font-family:monospace'>› {m}</small>",
                            unsafe_allow_html=True)
            st.rerun()

    st.markdown('<hr class="fancy-hr">', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("← Back"): st.session_state.step = 3; st.rerun()
    with c2:
        if st.button("Next → Correlation"): st.session_state.step = 5; st.rerun()

# ══════════════════════════════════════════════════════════════════
#  STEP 5 — CORRELATION
# ══════════════════════════════════════════════════════════════════
elif step == 5:
    st.markdown('<div class="section-heading">Correlation of Numerical Columns</div>',
                unsafe_allow_html=True)

    df_w     = st.session_state.df_clean
    num_cols = df_w.select_dtypes(include="number").columns.tolist()

    if len(num_cols) < 2:
        st.info("Need at least 2 numeric columns for correlation analysis.")
        st.stop()

    method = st.selectbox("Correlation method", ["pearson","spearman","kendall"])
    corr   = df_w[num_cols].corr(method=method)

    tab_heat, tab_pairs, tab_rank, tab_scatter = st.tabs(
        ["Heatmap", "Pair Plot", "Ranked Pairs", "Scatter Explorer"])

    with tab_heat:
        fig, ax = plt.subplots(figsize=(max(6, len(num_cols)*0.9), max(5, len(num_cols)*0.8)))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        cmap = sns.diverging_palette(260, 20, s=80, l=45, as_cmap=True)
        sns.heatmap(corr, mask=mask, cmap=cmap, ax=ax,
                    annot=True, fmt=".2f", annot_kws={"size":9},
                    linewidths=0.5, linecolor=MAT_BG, vmin=-1, vmax=1,
                    cbar_kws={"shrink":0.6,"pad":0.02})
        ax.set_title(f"{method.title()} Correlation Matrix")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.tick_params(axis="y", rotation=0,  labelsize=8)
        fig.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

    with tab_pairs:
        sel = st.multiselect("Columns", num_cols,
                             default=num_cols[:min(5,len(num_cols))], key="pair_sel")
        if len(sel) >= 2:
            n   = len(sel)
            fig, axes = plt.subplots(n, n, figsize=(n*2.5, n*2.3))
            for i, ci in enumerate(sel):
                for j, cj in enumerate(sel):
                    ax = axes[i][j]
                    if i == j:
                        ax.hist(df_w[ci].dropna(), bins=20, color=MAT_ACC,
                                edgecolor=MAT_BG, linewidth=0.3)
                    elif i > j:
                        ax.scatter(df_w[cj], df_w[ci], s=3, alpha=0.4,
                                   color=MAT_OK, edgecolors="none")
                        valid = df_w[[ci,cj]].dropna()
                        if len(valid) > 2:
                            m_, b_ = np.polyfit(valid[cj], valid[ci], 1)
                            xs = np.linspace(valid[cj].min(), valid[cj].max(), 50)
                            ax.plot(xs, m_*xs+b_, color=MAT_WARN, lw=1)
                    else:
                        r = corr.loc[ci, cj]
                        ax.text(0.5, 0.5, f"{r:.2f}", ha="center", va="center",
                                fontsize=13, fontweight="bold",
                                color=MAT_OK if abs(r) > 0.5 else MAT_TEXT,
                                transform=ax.transAxes)
                        ax.set_facecolor("#0a0a18")
                    if i == n-1: ax.set_xlabel(cj, fontsize=7)
                    else:        ax.set_xticks([])
                    if j == 0:   ax.set_ylabel(ci, fontsize=7)
                    else:        ax.set_yticks([])
            fig.suptitle(f"Pair Plot ({method})", y=1.01, fontsize=11)
            fig.tight_layout(pad=0.4)
            st.pyplot(fig, use_container_width=True); plt.close(fig)

    with tab_rank:
        pairs = []
        for i in range(len(num_cols)):
            for j in range(i+1, len(num_cols)):
                c1r, c2r = num_cols[i], num_cols[j]
                r = corr.loc[c1r, c2r]
                strength = ("Strong +"   if r >= 0.7  else
                            "Moderate +" if r >= 0.4  else
                            "Strong -"   if r <= -0.7 else
                            "Moderate -" if r <= -0.4 else "Weak")
                pairs.append({"Column A":c1r,"Column B":c2r,
                              "Correlation":round(r,4),"Strength":strength})
        rank_df = (pd.DataFrame(pairs)
                   .sort_values("Correlation", key=abs, ascending=False)
                   .reset_index(drop=True))
        st.dataframe(rank_df, use_container_width=True)

        top  = rank_df.head(15)
        lbls = [f"{r['Column A']} × {r['Column B']}" for _, r in top.iterrows()]
        vals = top["Correlation"].values
        clrs = [MAT_OK if v >= 0 else MAT_WARN for v in vals]
        fig, ax = plt.subplots(figsize=(9, max(4, len(top)*0.45)))
        ax.barh(lbls[::-1], vals[::-1], color=clrs[::-1], height=0.65)
        ax.axvline(0, color=MAT_LINE, lw=1)
        ax.set_xlim(-1, 1); ax.set_xlabel("Correlation coefficient")
        ax.set_title(f"Top {len(top)} Correlated Pairs ({method})")
        ax.grid(axis="x"); fig.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close(fig)

    with tab_scatter:
        cc1, cc2 = st.columns(2)
        with cc1: xc = st.selectbox("X axis", num_cols, index=0,                      key="sc_x")
        with cc2: yc = st.selectbox("Y axis", num_cols, index=min(1,len(num_cols)-1), key="sc_y")
        obj_cols  = df_w.select_dtypes(include="object").columns.tolist()
        color_col = st.selectbox("Color by (optional)", ["None"]+obj_cols, key="sc_col")
        valid = df_w[[xc,yc]].dropna()
        r_val = valid.corr(method=method).iloc[0,1]

        fig, ax = plt.subplots(figsize=(8, 5))
        palette = [MAT_ACC,MAT_OK,MAT_WARN,"#c084fc","#38bdf8",
                   "#f472b6","#fb923c","#34d399","#60a5fa","#a78bfa"]
        if color_col != "None" and color_col in df_w.columns:
            cats = df_w[color_col].fillna("None").astype(str)
            for idx, cat in enumerate(cats.unique()):
                mask = cats == cat
                ax.scatter(df_w.loc[mask, xc], df_w.loc[mask, yc],
                           s=15, alpha=0.65, label=str(cat)[:18],
                           color=palette[idx % len(palette)], edgecolors="none")
            ax.legend(fontsize=7, markerscale=1.5)
        else:
            ax.scatter(valid[xc], valid[yc], s=12, alpha=0.55,
                       color=MAT_ACC, edgecolors="none")
        if len(valid) > 2:
            m_, b_ = np.polyfit(valid[xc], valid[yc], 1)
            xs = np.linspace(valid[xc].min(), valid[xc].max(), 100)
            ax.plot(xs, m_*xs+b_, color=MAT_WARN, lw=2)
        ax.set_xlabel(xc); ax.set_ylabel(yc)
        ax.set_title(f"{yc} vs {xc}  |  {method} r = {r_val:.3f}")
        ax.grid(True); fig.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close(fig)

    # ── final summary ──
    st.markdown('<hr class="fancy-hr">', unsafe_allow_html=True)
    st.markdown("### Pipeline complete")
    fc = st.session_state.df_clean
    st.markdown(metric_html([
        (f"{len(fc):,}",                        "Final rows",       "ok"),
        (f"{fc.shape[1]}",                      "Columns",          "ok"),
        (f"{int(fc.isnull().sum().sum())}",      "Remaining nulls",  "ok"),
        (f"{int(fc.duplicated().sum())}",        "Remaining dupes",  "ok"),
        (f"{len(df)-len(fc)}",                   "Rows removed",     ""),
    ]), unsafe_allow_html=True)

    cc1, cc2, cc3 = st.columns(3)
    with cc1:
        if st.button("← Back"): st.session_state.step = 4; st.rerun()
    with cc2:
        st.download_button("⬇ Download CSV",
                           data=df_to_csv(fc),
                           file_name="cleaned.csv", mime="text/csv",
                           use_container_width=True)
    with cc3:
        if st.button("↺ Restart"):
            for k in ("df","df_clean","step"):
                st.session_state[k] = None if k != "step" else 0
            st.rerun()
