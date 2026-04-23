import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json
import json
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time
import urllib.parse

# ─────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CyberShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS — Dark, refined, high-contrast UI
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Root variables ── */
:root {
    --bg: #0a0c10;
    --surface: #111318;
    --surface2: #181c24;
    --border: #1e2330;
    --accent: #4f8ef7;
    --accent2: #a78bfa;
    --danger: #f87171;
    --safe: #34d399;
    --warn: #fbbf24;
    --text: #e2e8f0;
    --muted: #64748b;
    --font: 'Space Grotesk', sans-serif;
    --mono: 'JetBrains Mono', monospace;
}

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: var(--font) !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* Streamlit app background */
.stApp { background-color: var(--bg) !important; }
.stApp > header { background: transparent !important; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }
.sidebar-brand {
    font-size: 1.4rem; font-weight: 700;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.25rem;
}
.sidebar-sub { color: var(--muted) !important; font-size: 0.8rem; letter-spacing: 0.08em; text-transform: uppercase; }
.sidebar-step {
    display: flex; align-items: flex-start; gap: 10px;
    background: var(--surface2); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px; margin-bottom: 8px;
}
.sidebar-step-num {
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    color: white; border-radius: 50%; width: 22px; height: 22px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.75rem; font-weight: 700; flex-shrink: 0; margin-top: 1px;
}
.sidebar-step-text { font-size: 0.85rem; color: var(--text); line-height: 1.4; }

/* ── Page header ── */
.hero-header {
    background: linear-gradient(135deg, #0f1923 0%, #0d1117 50%, #0f1923 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(ellipse at 20% 50%, rgba(79,142,247,0.08) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 50%, rgba(167,139,250,0.06) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-size: 2rem; font-weight: 700; margin: 0;
    background: linear-gradient(135deg, #e2e8f0 30%, var(--accent));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-subtitle { color: var(--muted); font-size: 0.95rem; margin: 0.4rem 0 0; }
.hero-badge {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(79,142,247,0.1); border: 1px solid rgba(79,142,247,0.25);
    border-radius: 20px; padding: 4px 12px; font-size: 0.75rem;
    color: var(--accent); font-weight: 600; letter-spacing: 0.04em;
    margin-top: 0.75rem;
}

/* ── Tab styling ── */
[data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-radius: 10px !important;
    padding: 4px !important;
    border: 1px solid var(--border) !important;
    gap: 4px !important;
}
[data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 7px !important;
    color: var(--muted) !important;
    font-weight: 500 !important;
    padding: 8px 20px !important;
    border: none !important;
    transition: all 0.2s !important;
}
[aria-selected="true"][data-baseweb="tab"] {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}
[data-baseweb="tab-highlight"] { display: none !important; }
[data-baseweb="tab-border"] { display: none !important; }

/* ── Inputs & Textarea ── */
.stTextArea textarea, .stTextInput input {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: var(--font) !important;
    font-size: 0.95rem !important;
    transition: border-color 0.2s !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(79,142,247,0.12) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), #6366f1) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s !important;
    letter-spacing: 0.02em !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(79,142,247,0.35) !important;
}
.stButton > button[kind="secondary"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
}

/* ── Containers ── */
[data-testid="stVerticalBlockBorderWrapper"] > div > div {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 1.2rem 1.5rem !important;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 0.8rem !important; font-weight: 500 !important; letter-spacing: 0.06em !important; text-transform: uppercase !important; }
[data-testid="stMetricValue"] { color: var(--text) !important; font-weight: 700 !important; font-size: 2rem !important; }

/* ── Selectbox / File uploader ── */
[data-testid="stSelectbox"] > div > div {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: var(--surface2) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
}

/* ── Alerts ── */
.stAlert { border-radius: 10px !important; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border-radius: 10px !important; overflow: hidden !important; }

/* ── Progress bar ── */
.stProgress > div > div > div { background: linear-gradient(90deg, var(--accent), var(--accent2)) !important; }

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Custom Result Cards ── */
.result-card {
    border-radius: 14px; padding: 1.5rem 2rem;
    margin-top: 1.5rem; border: 1px solid;
    position: relative; overflow: hidden;
}
.result-card.toxic {
    background: rgba(248,113,113,0.07);
    border-color: rgba(248,113,113,0.3);
}
.result-card.safe {
    background: rgba(52,211,153,0.07);
    border-color: rgba(52,211,153,0.3);
}
.result-card-label {
    font-size: 1.25rem; font-weight: 700; margin-bottom: 0.5rem;
}
.result-card.toxic .result-card-label { color: var(--danger); }
.result-card.safe .result-card-label { color: var(--safe); }
.result-card-score {
    font-family: var(--mono); font-size: 2.5rem; font-weight: 600;
    margin: 0.5rem 0;
}
.result-card.toxic .result-card-score { color: var(--danger); }
.result-card.safe .result-card-score { color: var(--safe); }
.result-card-tip { color: var(--muted); font-size: 0.9rem; margin-top: 0.75rem; line-height: 1.6; }

/* ── Section headers ── */
.section-title {
    font-size: 1rem; font-weight: 600; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.08em;
    margin: 1.5rem 0 1rem; display: flex; align-items: center; gap: 8px;
}
.section-title::after { content: ''; flex: 1; height: 1px; background: var(--border); }

/* ── Confidence bar ── */
.conf-bar-wrap { margin: 1rem 0 0.25rem; }
.conf-bar-label { font-size: 0.8rem; color: var(--muted); margin-bottom: 6px; font-weight: 500; }
.conf-bar-track { height: 8px; background: var(--border); border-radius: 99px; overflow: hidden; }
.conf-bar-fill { height: 100%; border-radius: 99px; transition: width 0.6s ease; }
.conf-bar-fill.toxic { background: linear-gradient(90deg, #f87171, #ef4444); }
.conf-bar-fill.safe  { background: linear-gradient(90deg, #34d399, #10b981); }

/* ── URL input area ── */
.url-hint { font-size: 0.8rem; color: var(--muted); margin-top: 4px; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}
[data-testid="stExpanderToggleIcon"] { color: var(--muted) !important; }

/* ── Download button ── */
[data-testid="stDownloadButton"] > button {
    width: 100% !important;
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
}
[data-testid="stDownloadButton"] > button:hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
    box-shadow: none !important;
    transform: none !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# FIX #1 — Deterministic text cleaning
# Uses the same full pipeline as training (stopwords + lemmatisation)
# ─────────────────────────────────────────────
import nltk
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_stop_words = set(stopwords.words('english'))
_lemmatizer = WordNetLemmatizer()

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    cleaned = [_lemmatizer.lemmatize(w) for w in words if w not in _stop_words]
    return " ".join(cleaned)

# ─────────────────────────────────────────────
# FIX #2 — Load assets once; set TF to deterministic mode
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_assets():
    import os, random, numpy as np
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    random.seed(42); np.random.seed(42); tf.random.set_seed(42)

    model = tf.keras.models.load_model('cyberbullying_model (2).keras')
    with open('tokenizer.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
        tokenizer = tokenizer_from_json(data)
    return model, tokenizer

try:
    model, tokenizer = load_assets()
    assets_loaded = True
except Exception as e:
    assets_loaded = False
    _load_error = str(e)

# ─────────────────────────────────────────────
# Shared prediction helper
# ─────────────────────────────────────────────
def predict_texts(texts: list[str]) -> list[float]:
    """Return raw sigmoid scores (0-1) for a list of texts."""
    cleaned = [clean_text(t) for t in texts]
    seqs = tokenizer.texts_to_sequences(cleaned)
    padded = pad_sequences(seqs, maxlen=100)
    preds = model.predict(padded, verbose=0)
    return preds.flatten().tolist()

# ─────────────────────────────────────────────
# URL parsing helpers
# ─────────────────────────────────────────────
def _extract_youtube_video_id(url: str):
    """Return video ID or None."""
    patterns = [
        r'(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})',
        r'(?:embed|shorts)/([A-Za-z0-9_-]{11})',
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None

def fetch_youtube_comments(url: str, api_key: str, max_comments: int = 100):
    """
    Fetch top-level comments via YouTube Data API v3.
    Returns (video_title, list_of_comment_strings) or raises ValueError.
    """
    import urllib.request
    vid_id = _extract_youtube_video_id(url)
    if not vid_id:
        raise ValueError("Could not parse a YouTube video ID from that URL.")

    # Get video title
    info_url = (
        f"https://www.googleapis.com/youtube/v3/videos"
        f"?part=snippet&id={vid_id}&key={api_key}"
    )
    with urllib.request.urlopen(info_url, timeout=10) as r:
        info = json.loads(r.read())
    items = info.get('items', [])
    title = items[0]['snippet']['title'] if items else "Unknown Video"

    # Get comments (paginate up to max_comments)
    comments = []
    page_token = ""
    while len(comments) < max_comments:
        ct_url = (
            f"https://www.googleapis.com/youtube/v3/commentThreads"
            f"?part=snippet&videoId={vid_id}&maxResults=100"
            f"&textFormat=plainText&key={api_key}"
        )
        if page_token:
            ct_url += f"&pageToken={page_token}"
        with urllib.request.urlopen(ct_url, timeout=10) as r:
            data = json.loads(r.read())
        for item in data.get('items', []):
            text = item['snippet']['topLevelComment']['snippet']['textDisplay']
            comments.append(text)
        page_token = data.get('nextPageToken', '')
        if not page_token:
            break

    return title, comments[:max_comments]

def _is_youtube_url(url: str) -> bool:
    return bool(re.search(r'youtube\.com|youtu\.be', url))

def _is_twitter_url(url: str) -> bool:
    return bool(re.search(r'twitter\.com|x\.com', url))

def _parse_twitter_tweet_id(url: str):
    m = re.search(r'status/(\d+)', url)
    return m.group(1) if m else None

def fetch_twitter_replies(url: str, bearer_token: str, max_replies: int = 50):
    """
    Fetch replies to a tweet via Twitter API v2.
    Returns (tweet_text, list_of_reply_strings) or raises ValueError.
    """
    import urllib.request
    tweet_id = _parse_twitter_tweet_id(url)
    if not tweet_id:
        raise ValueError("Could not parse a Tweet/post ID from that URL.")

    headers = {"Authorization": f"Bearer {bearer_token}"}

    # Get original tweet text
    tw_url = f"https://api.twitter.com/2/tweets/{tweet_id}?tweet.fields=text"
    req = urllib.request.Request(tw_url, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as r:
        tw_data = json.loads(r.read())
    tweet_text = tw_data.get('data', {}).get('text', 'Unknown tweet')

    # Search replies
    search_url = (
        f"https://api.twitter.com/2/tweets/search/recent"
        f"?query=conversation_id:{tweet_id}"
        f"&tweet.fields=text&max_results=100"
    )
    req2 = urllib.request.Request(search_url, headers=headers)
    with urllib.request.urlopen(req2, timeout=10) as r:
        s_data = json.loads(r.read())

    replies = [t['text'] for t in s_data.get('data', [])]
    return tweet_text, replies[:max_replies]

# ─────────────────────────────────────────────
# Analytics dashboard builder (shared by CSV + URL tabs)
# ─────────────────────────────────────────────
def render_analytics(df: pd.DataFrame, text_col: str, source_label: str = ""):
    total = len(df)
    toxic_df = df[df['Classification'] == 'Toxic']
    safe_df  = df[df['Classification'] == 'Safe']
    toxic_n = len(toxic_df)
    safe_n  = len(safe_df)
    toxic_pct = toxic_n / total * 100 if total else 0

    st.markdown(f'<div class="section-title">📊 Executive Summary {source_label}</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Comments", f"{total:,}")
    c2.metric("🚨 Toxic", f"{toxic_n:,}", f"{toxic_pct:.1f}%", delta_color="inverse")
    c3.metric("✅ Safe", f"{safe_n:,}")
    c4.metric("Avg Toxicity Score", f"{df['Toxicity_Score'].mean():.3f}")

    st.markdown('<div class="section-title">📈 Visualizations</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    _plot_cfg = dict(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#94a3b8', family='Space Grotesk'),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    color_map = {'Toxic': '#f87171', 'Safe': '#34d399'}

    with col1:
        with st.container(border=True):
            fig_pie = px.pie(
                df, names='Classification', title='Toxicity Ratio',
                hole=0.55, color='Classification', color_discrete_map=color_map,
            )
            fig_pie.update_traces(textfont_color='white', textfont_size=13)
            fig_pie.update_layout(**_plot_cfg, title_font_color='#e2e8f0', title_font_size=14)
            st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        with st.container(border=True):
            fig_hist = px.histogram(
                df, x='Toxicity_Score', nbins=25,
                title='Confidence Score Distribution',
                color='Classification', color_discrete_map=color_map,
            )
            fig_hist.add_vline(x=0.5, line_dash='dash', line_color='#64748b', annotation_text='Decision boundary')
            fig_hist.update_layout(**_plot_cfg, title_font_color='#e2e8f0', title_font_size=14,
                                   bargap=0.05, xaxis=dict(gridcolor='#1e2330'), yaxis=dict(gridcolor='#1e2330'))
            st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown('<div class="section-title">🗂 Moderation Queue</div>', unsafe_allow_html=True)
    with st.expander(f"🚨 Flagged Toxic Comments — {toxic_n} items"):
        st.dataframe(
            toxic_df[[text_col, 'Toxicity_Score']].sort_values('Toxicity_Score', ascending=False),
            use_container_width=True, hide_index=True,
        )
    with st.expander(f"✅ Safe Comments — {safe_n} items"):
        st.dataframe(safe_df[[text_col, 'Toxicity_Score']], use_container_width=True, hide_index=True)

    # Download
    st.download_button(
        label="📥 Download Full Moderation Report (CSV)",
        data=df.to_csv(index=False).encode('utf-8'),
        file_name='toxicity_report.csv',
        mime='text/csv',
    )

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-brand">🛡️ CyberShield AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Deep Learning Toxicity Detector</div>', unsafe_allow_html=True)
    st.write("")

    if assets_loaded:
        st.success("✅ Model loaded successfully", icon="🤖")
    else:
        st.error(f"❌ Model failed to load\n\n`{_load_error}`")

    st.divider()
    st.markdown("**How to use**")
    for i, step in enumerate([
        ("💬 Single Check", "Type a message for instant analysis."),
        ("📊 Bulk CSV", "Upload a CSV to batch-scan thousands of comments."),
        ("🔗 URL Scan", "Paste a YouTube or X/Twitter URL to scan live comments."),
    ], 1):
        st.markdown(f"""
        <div class="sidebar-step">
            <div class="sidebar-step-num">{i}</div>
            <div class="sidebar-step-text"><strong>{step[0]}</strong><br>{step[1]}</div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.caption("🎓 Final Year Project · Deep Learning")
    st.caption("🧠 Bi-LSTM · TensorFlow · Keras")

# ─────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <div class="hero-title">Social Media Toxicity Analyzer</div>
    <div class="hero-subtitle">Advanced Deep Learning Detection System powered by Bi-LSTM Networks</div>
    <div class="hero-badge">⚡ Real-time · Batch · Live URL Scanning</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["💬 Single Text Scanner", "📊 Bulk CSV Analytics", "🔗 URL Live Scanner"])

# ══════════════════════════════════════════════
# TAB 1 — SINGLE TEXT SCANNER
# ══════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">Scan a Message</div>', unsafe_allow_html=True)
    with st.container(border=True):
        user_input = st.text_area(
            "Paste or type a comment:",
            placeholder="e.g.  You are such a wonderful person!",
            height=130,
            label_visibility="collapsed",
        )
        col_l, col_c, col_r = st.columns([1, 2, 1])
        with col_c:
            analyze_btn = st.button("🔍 Analyze Text", use_container_width=True)

    if analyze_btn:
        if not assets_loaded:
            st.error("⚠️ Model not loaded. Please check your files.")
        elif not user_input.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Running inference…"):
                score = predict_texts([user_input])[0]   # deterministic every time

            toxic = score > 0.5
            label_class = "toxic" if toxic else "safe"
            label_icon  = "🚨 CYBERBULLYING DETECTED" if toxic else "✅ SAFE MESSAGE"
            display_pct = f"{score*100:.1f}%" if toxic else f"{(1-score)*100:.1f}%"
            tip = (
                "⚠️ This message violates community guidelines. Consider removing or flagging it for review."
                if toxic else
                "✔ This message appears friendly or neutral and is safe to publish."
            )
            bar_pct = score if toxic else (1 - score)

            st.markdown(f"""
            <div class="result-card {label_class}">
                <div class="result-card-label">{label_icon}</div>
                <div class="result-card-score">{display_pct}</div>
                <div class="conf-bar-wrap">
                    <div class="conf-bar-label">Confidence</div>
                    <div class="conf-bar-track">
                        <div class="conf-bar-fill {label_class}" style="width:{bar_pct*100:.1f}%"></div>
                    </div>
                </div>
                <div class="result-card-tip">{tip}</div>
            </div>
            """, unsafe_allow_html=True)

# ══════════════════════════════════════════════
# TAB 2 — BULK CSV ANALYTICS
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">Upload Dataset for Batch Analysis</div>', unsafe_allow_html=True)
    with st.container(border=True):
        uploaded_file = st.file_uploader("Drop a CSV file here", type=['csv'])

    if uploaded_file and assets_loaded:
        df_raw = pd.read_csv(uploaded_file)
        text_col = st.selectbox("Select the text column:", df_raw.columns.tolist())

        if st.button("🚀 Generate Dashboard", key="csv_dash"):
            prog = st.progress(0, text="Initialising…")
            prog.progress(20, text="Cleaning text…")
            prog.progress(50, text="Running model…")
            scores = predict_texts(df_raw[text_col].astype(str).tolist())
            prog.progress(90, text="Building dashboard…")
            df_raw['Toxicity_Score'] = scores
            df_raw['Classification'] = ['Toxic' if s > 0.5 else 'Safe' for s in scores]
            prog.progress(100, text="Done!")
            time.sleep(0.4)
            prog.empty()
            st.divider()
            render_analytics(df_raw, text_col)

# ══════════════════════════════════════════════
# TAB 3 — URL LIVE SCANNER (NEW FEATURE)
# ══════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">Live Comment Analysis via URL</div>', unsafe_allow_html=True)

    st.info(
        "Paste a **YouTube video URL** or a **X/Twitter post URL** below. "
        "The system will fetch live comments/replies and run toxicity analysis on them.",
        icon="ℹ️"
    )

    with st.container(border=True):
        url_input = st.text_input(
            "Social Media URL",
            placeholder="https://www.youtube.com/watch?v=...  or  https://x.com/user/status/...",
            label_visibility="collapsed",
        )
        st.markdown('<p class="url-hint">Supported: YouTube (youtube.com / youtu.be) · X / Twitter (x.com / twitter.com)</p>', unsafe_allow_html=True)

    # Detect platform from URL and request matching API credentials
    if url_input.strip():
        if _is_youtube_url(url_input):
            platform = "youtube"
        elif _is_twitter_url(url_input):
            platform = "twitter"
        else:
            platform = None
            st.error("⚠️ URL not recognised. Supported platforms: YouTube, X/Twitter.")

        if platform == "youtube":
            st.markdown("**YouTube Data API v3 Key**")
            yt_key = st.text_input(
                "YouTube API Key",
                type="password",
                placeholder="AIza...",
                help="Get a key at console.cloud.google.com · YouTube Data API v3",
                label_visibility="collapsed",
            )
            max_yt = st.slider("Max comments to fetch", 20, 500, 100, 10)
            scan_btn = st.button("🚀 Fetch & Analyse", key="yt_scan")

            if scan_btn:
                if not yt_key.strip():
                    st.error("Please enter a YouTube API Key.")
                elif not assets_loaded:
                    st.error("Model not loaded.")
                else:
                    try:
                        with st.spinner("Fetching YouTube comments…"):
                            title, comments = fetch_youtube_comments(url_input, yt_key, max_yt)
                        if not comments:
                            st.warning("No comments were found for this video (comments may be disabled).")
                        else:
                            with st.spinner(f"Analysing {len(comments)} comments…"):
                                scores = predict_texts(comments)
                            df_yt = pd.DataFrame({
                                'comment': comments,
                                'Toxicity_Score': scores,
                                'Classification': ['Toxic' if s > 0.5 else 'Safe' for s in scores],
                            })
                            st.success(f"✅ Fetched **{len(comments)}** comments from: *{title}*")
                            st.divider()
                            render_analytics(df_yt, 'comment', f"— {title[:50]}")
                    except Exception as e:
                        st.error(f"Error: {e}")

        elif platform == "twitter":
            st.markdown("**X / Twitter API Bearer Token**")
            tw_token = st.text_input(
                "Bearer Token",
                type="password",
                placeholder="AAAA...",
                help="Get a Bearer Token from developer.x.com",
                label_visibility="collapsed",
            )
            max_tw = st.slider("Max replies to fetch", 10, 200, 50, 10)
            scan_btn2 = st.button("🚀 Fetch & Analyse", key="tw_scan")

            if scan_btn2:
                if not tw_token.strip():
                    st.error("Please enter a Bearer Token.")
                elif not assets_loaded:
                    st.error("Model not loaded.")
                else:
                    try:
                        with st.spinner("Fetching tweet replies…"):
                            tweet_text, replies = fetch_twitter_replies(url_input, tw_token, max_tw)
                        if not replies:
                            st.warning("No replies found (the tweet may have no replies or the API search window has passed).")
                        else:
                            with st.spinner(f"Analysing {len(replies)} replies…"):
                                scores = predict_texts(replies)
                            df_tw = pd.DataFrame({
                                'reply': replies,
                                'Toxicity_Score': scores,
                                'Classification': ['Toxic' if s > 0.5 else 'Safe' for s in scores],
                            })
                            # Also analyse the original tweet
                            orig_score = predict_texts([tweet_text])[0]
                            orig_label = "🚨 Toxic" if orig_score > 0.5 else "✅ Safe"
                            st.success(f"✅ Analysed **{len(replies)}** replies")
                            with st.container(border=True):
                                st.markdown(f"**Original Tweet:** _{tweet_text[:200]}_")
                                st.markdown(f"**Tweet Classification:** {orig_label} · Score: `{orig_score:.3f}`")
                            st.divider()
                            render_analytics(df_tw, 'reply', "— Tweet Replies")
                    except Exception as e:
                        st.error(f"Error: {e}")

    else:
        # Empty state illustration
        st.markdown("""
        <div style="text-align:center; padding: 3rem 1rem; color: #475569;">
            <div style="font-size:3rem; margin-bottom:1rem;">🔗</div>
            <div style="font-size:1.1rem; font-weight:600; color:#64748b;">Paste a URL above to begin</div>
            <div style="font-size:0.85rem; margin-top:0.5rem; color:#475569;">
                YouTube videos and X/Twitter posts are supported
            </div>
        </div>
        """, unsafe_allow_html=True)