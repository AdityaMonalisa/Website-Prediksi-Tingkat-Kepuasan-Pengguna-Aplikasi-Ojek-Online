import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from google_play_scraper import Sort, reviews
import time

# --- CONFIG ---
st.set_page_config(page_title="Ojol Insights Pro v6.1", page_icon="🚖", layout="wide")

# --- DARK MODERN UI & CSS ---
st.markdown("""
<style>
.stApp {
background: linear-gradient(135deg, #0b1220, #0f1b2d) !important;}
html, body, [class*="css"] { color: #e5e7eb !important; font-size: 15px; }
h1 { color: #ffffff !important; font-weight: 900; }
h2, h3 { color: #f1f5f9 !important; font-weight: 700; }
label { color: #cbd5e1 !important; font-weight: 500; }
[data-testid="stSidebar"] { background: #0b1220; border-right: 1px solid #1e293b; }

/* DROPDOWN */
div[data-baseweb="select"] > div { background-color: #ffffff !important; border-radius: 10px !important; }
div[data-baseweb="select"] span { color: #000000 !important; font-weight: 500 !important; }

/* DOWNLOAD BUTTON */
div.stDownloadButton > button {
    background-color: #ffffff !important;
    color: #000000 !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}
div.stDownloadButton > button:hover {
    background-color: #f1f5f9 !important;
    color: #000000 !important;
}

/* SIDEBAR BUTTON */
[data-testid="stSidebar"] button {
    background: linear-gradient(135deg, #00e676, #38bdf8) !important;
    color: #0b1220 !important;
    font-weight: 800 !important;
    border-radius: 10px !important;
}

/* METRIC */
div[data-testid="stMetric"] { 
    background: linear-gradient(135deg, #0b1220, #111c2e); 
    border: 1px solid #1e293b; 
    padding: 18px; 
    border-radius: 16px; 
}
div[data-testid="stMetricValue"] { 
    color: #ffffff !important; 
    font-weight: 800 !important; 
}

/* PLOT */
div.stPlotlyChart { 
    background: #0b1220; 
    border-radius: 16px; 
    padding: 10px; 
}
.js-plotly-plot, .plotly, .plot-container {
    background-color: #0b1220 !important;
}

/* =========================
   FIX TABLE (DETAIL DATA)
========================= */
[data-testid="stDataFrame"] {
    background-color: #0f172a !important;
    border-radius: 12px;
    border: 1px solid #1e293b;
}
[data-testid="stDataFrame"] thead tr th {
    background-color: #1e293b !important;
    color: #ffffff !important;
    font-weight: 700;
}
[data-testid="stDataFrame"] tbody tr td {
    color: #e5e7eb !important;
    background-color: #0f172a !important;
}
[data-testid="stDataFrame"] tbody tr:hover td {
    background-color: #1e293b !important;
}

/* EXPANDER */
details {
    background-color: #0b1220 !important;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 10px;
}
summary {
    color: #f1f5f9 !important;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL ---
@st.cache_resource
def load_all_models():
    try:
        model = joblib.load("models/model.pkl")
        tfidf = joblib.load("models/tfidf.pkl")
        mlb = joblib.load("models/mlb.pkl")
        return model, tfidf, mlb
    except Exception as e:
        st.error(f"❌ Gagal load model: {e}")
        return None, None, None

model, tfidf, mlb = load_all_models()

# --- SCRAPING ---
@st.cache_data
def get_reviews(app_id, selected_year):
    all_data = []
    token = None
    max_iterations = 250
    
    status_scan = st.empty()
    
    for i in range(max_iterations):
        try:
            res, token = reviews(
                app_id, lang='id', country='id', 
                sort=Sort.NEWEST, count=200, continuation_token=token
            )
            if not res: break
            
            df_batch = pd.DataFrame(res)
            df_batch['at'] = pd.to_datetime(df_batch['at'])
            
            df_year = df_batch[df_batch['at'].dt.year == selected_year]
            if not df_year.empty:
                all_data.extend(df_year.to_dict('records'))
            
            min_date = df_batch['at'].min()
            status_scan.info(f"🔄 Deep Scanning... | {min_date.strftime('%d %B %Y')}")
            
            if min_date.year < selected_year:
                break
                
            if not token: break
            time.sleep(0.05)
            
        except Exception:
            time.sleep(1)
            continue

    status_scan.empty()
    return pd.DataFrame(all_data)

# --- SIDEBAR ---
with st.sidebar:
    st.title("⚙️ Settings")
    dict_apps = {"Grab": "com.grabtaxi.passenger", "Gojek": "com.gojek.app", "Maxim": "com.taxsee.taxsee", "inDrive": "sinet.startup.inDriver"}
    selected_app_name = st.selectbox("Pilih Aplikasi", list(dict_apps.keys()))
    app_id = dict_apps[selected_app_name]
    selected_year = st.selectbox("Pilih Tahun", list(range(2026, 2019, -1)))
    run_btn = st.button("🚀 Jalankan Analisis")

# --- MAIN ---
st.title("🚖 Dashboard Ojol Insights")

if run_btn:
    with st.spinner(f"Mengambil data lengkap tahun {selected_year}..."):
        df_final = get_reviews(app_id, selected_year)

    if df_final is None or df_final.empty:
        st.error("❌ Data tidak ditemukan")
        st.stop()

    df_final = df_final.drop_duplicates(subset=['content'])

    # PREDIKSI
    if model and tfidf and mlb:
        texts = df_final['content'].fillna("")
        X = tfidf.transform(texts)
        y_pred = model.predict(X)
        labels = mlb.inverse_transform(y_pred)

        sentimen_keywords = ['puas', 'netral', 'tidak puas']
        df_final['sentimen'] = [next((l for l in lab if l and l.lower() in sentimen_keywords), 'netral') for lab in labels]

        def map_kategori(lab):
            for l in lab:
                if not l: continue
                l = l.lower()
                if 'driver' in l: return 'Driver'
                elif 'sistem' in l or 'aplikasi' in l or 'error' in l: return 'Sistem'
            return 'Lainnya'

        df_final['kategori'] = [map_kategori(lab) for lab in labels]
        df_final['sentimen'] = df_final['sentimen'].str.title()
        df_final['kategori'] = df_final['kategori'].str.title()

    # METRICS
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Ulasan", len(df_final))
    c2.metric("⭐ Rating", f"{df_final['score'].mean():.2f}")
    c3.metric("Isu Utama", df_final['kategori'].value_counts().idxmax())

    # VISUAL
    st.markdown("## 📊 Dashboard Insight")
    col1, col2 = st.columns(2)

    with col1:
        fig_pie = px.pie(df_final, names='sentimen', hole=0.6, template="plotly_dark")
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        df_bar = df_final['kategori'].value_counts().reset_index()
        df_bar.columns = ['kategori', 'jumlah']
        fig_bar = px.bar(df_bar, x='kategori', y='jumlah', color='kategori', text_auto=True, template="plotly_dark")
        st.plotly_chart(fig_bar, use_container_width=True)

    # TREND BULANAN
    st.markdown("## 📈 Trend Bulanan")
    df_trend = df_final.copy()
    df_trend['at'] = pd.to_datetime(df_trend['at'])
    df_trend['bulan_idx'] = df_trend['at'].dt.month

    summary = df_trend.groupby(['bulan_idx', 'kategori']).size().reset_index(name='jumlah')
    list_bulan = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    list_kat = ['Driver','Sistem','Lainnya']

    reindexed_data = []
    for m in range(1,13):
        for k in list_kat:
            val = summary[(summary['bulan_idx']==m)&(summary['kategori']==k)]['jumlah'].values
            reindexed_data.append({'Bulan':list_bulan[m-1],'Kategori':k,'Jumlah':val[0] if len(val)>0 else 0})

    df_plot = pd.DataFrame(reindexed_data)
    fig_line = px.line(df_plot, x='Bulan', y='Jumlah', color='Kategori', markers=True, template="plotly_dark")
    fig_line.update_xaxes(categoryorder='array', categoryarray=list_bulan)
    st.plotly_chart(fig_line, use_container_width=True)

    # DETAIL
    with st.expander("🔍 Detail Data"):
        st.dataframe(df_final[['at','userName','content','sentimen','kategori']])

    # EXPORT
    st.markdown("## 💾 Export Data")
    st.download_button("📥 Download Semua Data", df_final.to_csv(index=False).encode('utf-8'),
                       file_name="data.csv")

    st.markdown("## 🎯 Filter Download")
    f_sent = st.selectbox("Sentimen", ["Semua"] + sorted(df_final['sentimen'].unique()))
    f_kat = st.selectbox("Kategori", ["Semua"] + sorted(df_final['kategori'].unique()))

    df_filter = df_final.copy()
    if f_sent != "Semua": df_filter = df_filter[df_filter['sentimen'] == f_sent]
    if f_kat != "Semua": df_filter = df_filter[df_filter['kategori'] == f_kat]

    st.download_button("📥 Download Filter", df_filter.to_csv(index=False).encode('utf-8'),
                       file_name="filtered.csv")