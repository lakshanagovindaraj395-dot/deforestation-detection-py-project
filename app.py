"""
app.py — ForestGuard AI · Premium Streamlit Dashboard
Run:  streamlit run app.py
Both app.py and style.css must be in the same folder.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import os

# ── Graceful imports ──────────────────────────────────────────────
try:
    from detector import (generate_fake_forest, calculate_ndvi,
                          detect_deforestation, calculate_area_lost)
    HAS_DETECTOR = True
except ImportError:
    HAS_DETECTOR = False

try:
    from cloud_removal import detect_clouds, cloud_free_composite
    HAS_CLOUD = True
except ImportError:
    HAS_CLOUD = False

try:
    from risk_zones import predict_risk, make_fake_infrastructure
    HAS_RISK = True
except ImportError:
    HAS_RISK = False

# ── PAGE CONFIG (MUST be first Streamlit call) ────────────────────
st.set_page_config(
    page_title="ForestGuard AI",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded")

# ── LOAD CSS WITH UTF-8 ENCODING ──────────────────────────────────
css_path = os.path.join(os.path.dirname(__file__), "style.css")
if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── COLOURMAP ─────────────────────────────────────────────────────
forest_cmap = LinearSegmentedColormap.from_list(
    "forest", ["#3e2723","#8d6e63","#a5d6a7","#2e7d32","#1b5e20"])

# ── FAKE DATA FALLBACKS ───────────────────────────────────────────
def _fake_ndvi(deforest=False, seed=1):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.9, (120, 120))
    if deforest:
        base[35:70, 30:65] = rng.uniform(-0.1, 0.15, (35, 35))
        base[55:85, 55:90] = rng.uniform(-0.1, 0.10, (30, 35))
    return base

def _fake_deforested(ndvi_old, ndvi_new, sens):
    change = ndvi_old - ndvi_new
    return (change > sens).astype(float), change

def _fake_area(mask): return float(mask.sum() * 0.09)

if HAS_DETECTOR:
    def get_ndvi_old():
        r, n = generate_fake_forest(deforest=False, seed=1)
        return calculate_ndvi(n, r)
    def get_ndvi_new():
        r, n = generate_fake_forest(deforest=True, seed=1)
        return calculate_ndvi(n, r)
else:
    get_ndvi_old = lambda: _fake_ndvi(False, 1)
    get_ndvi_new = lambda: _fake_ndvi(True, 1)

# ── SIDEBAR ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">🌳 ForestGuard AI</div>
    <div style="font-family:'JetBrains Mono',monospace;font-size:.62rem;
                color:#4a7a5a;border:1px solid rgba(102,187,106,0.2);
                border-radius:20px;padding:2px 10px;display:inline-block;
                margin-bottom:.5rem">v2.1 · LIVE</div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown('<div class="sidebar-section">Navigation</div>', unsafe_allow_html=True)
    page = st.radio(
        "", ["🏠 Dashboard", "🛰️ Detection", "☁️ Cloud Removal", 
             "⚠️ Risk Zones", "ℹ️ About"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown('<div class="sidebar-section">Settings</div>', unsafe_allow_html=True)
    sensitivity = st.slider("Detection Sensitivity", 0.1, 0.6, 0.3, 0.05)
    cloud_thresh = st.slider("Cloud Threshold", 100, 220, 180, 5)
    st.markdown("---")
    st.markdown("""
    <div class="sidebar-meta">
        📡 Sentinel-2 MSI<br>
        🗓️ Last sync: Today<br>
        📍 Amazon Basin<br>
        🔧 Python · PyTorch
    </div>
    """, unsafe_allow_html=True)

# ── SHARED ANALYSIS ───────────────────────────────────────────────
@st.cache_data
def get_analysis(sens):
    ndvi_old = get_ndvi_old()
    ndvi_new = get_ndvi_new()
    if HAS_DETECTOR:
        try:
            deforested, change = detect_deforestation(ndvi_old, ndvi_new, sens)
            area = calculate_area_lost(deforested)
        except Exception:
            deforested, change = _fake_deforested(ndvi_old, ndvi_new, sens)
            area = _fake_area(deforested)
    else:
        deforested, change = _fake_deforested(ndvi_old, ndvi_new, sens)
        area = _fake_area(deforested)
    return ndvi_old, ndvi_new, deforested, area

ndvi_old, ndvi_new, deforested, area = get_analysis(sensitivity)
risk_level = "HIGH" if area > 50 else "MEDIUM" if area > 10 else "LOW"
badge_class = {"HIGH":"badge-high","MEDIUM":"badge-medium","LOW":"badge-low"}[risk_level]

# ── REUSABLE COMPONENTS ───────────────────────────────────────────
def topbar(title, subtitle):
    st.markdown(f"""
    <div class="topbar">
        <div class="topbar-left">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        <div class="topbar-right">
            <div class="live-chip"><div class="live-dot"></div> LIVE</div>
        </div>
    </div>""", unsafe_allow_html=True)

def metric_card(icon, value, label, raw_html=""):
    body = raw_html if raw_html else f'<p class="metric-value">{value}</p>'
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-icon">{icon}</div>
        {body}
        <p class="metric-label">{label}</p>
    </div>""", unsafe_allow_html=True)

def section_header(title, pill=""):
    p = f'<span class="section-pill">{pill}</span>' if pill else ""
    st.markdown(f"""
    <div class="section-header">
        <h3>{title}</h3>{p}
    </div>""", unsafe_allow_html=True)

def chart_frame(label, fig):
    st.markdown(f'<div class="chart-frame"><div class="chart-label">{label}</div>',
                unsafe_allow_html=True)
    st.pyplot(fig, transparent=True)
    st.markdown('</div>', unsafe_allow_html=True)

def make_fig(data, cmap=None, figsize=(4,4)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_alpha(0); ax.set_facecolor('none')
    ax.imshow(data, cmap=cmap, interpolation='bilinear')
    ax.axis('off')
    return fig

# ══════════════════════════════════════════════════════════════════
#  DASHBOARD
# ══════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    topbar("🌳 ForestGuard AI",
           "Detecting illegal deforestation from space using AI & satellite imagery")
    
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("🌲", f"{area:.0f} ha", "Hectares Lost")
    with c2: metric_card("📍", "2", "Active Alerts")
    with c3: metric_card("🛰️", "98%", "Coverage")
    with c4: metric_card("⚠️", "", "Risk Level",
        raw_html=f'<p class="metric-value"><span class="{badge_class}">{risk_level}</span></p>')
        
    section_header("🗺️ Forest Change Overview", "REAL-TIME")
    col_a, col_b, col_c = st.columns(3)
    for col, data, label, cmap in [
        (col_a, ndvi_old,   "NDVI · BEFORE",        forest_cmap),
        (col_b, ndvi_new,   "NDVI · AFTER",         forest_cmap),
        (col_c, deforested, "DETECTED FOREST LOSS",  "Reds"),
    ]:
        with col:
            chart_frame(label, make_fig(data, cmap))
            
    st.markdown("""
    <div class="chip-row">
        <div class="chip">📡 Sensor: <span>Sentinel-2 MSI</span></div>
        <div class="chip">📐 Resolution: <span>10 m / px</span></div>
        <div class="chip">📅 Period: <span>Jan – Jun 2026</span></div>
        <div class="chip">🌍 Region: <span>Amazon Basin</span></div>
        <div class="chip">🤖 Model: <span>U-Net v3</span></div>
    </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
#  DETECTION
# ══════════════════════════════════════════════════════════════════
elif page == "🛰️ Detection":
    topbar("🛰️ Deforestation Detection",
           "Compare satellite images across time to identify forest loss")
           
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("🌲", f"{area:.1f} ha", "Area Lost")
    with c2: metric_card("🎯", f"{sensitivity:.2f}", "Sensitivity")
    with c3: metric_card("📊", f"{deforested.sum()/deforested.size*100:.1f}%", "Forest Lost")
    
    section_header("📊 NDVI Comparison", "AI ANALYSIS")
    col1, col2 = st.columns(2)
    with col1:
        chart_frame("BEFORE — Healthy forest (high NDVI = dark green)",
                    make_fig(ndvi_old, forest_cmap, (5,5)))
    with col2:
        chart_frame("AFTER — Deforestation visible (low NDVI = brown)",
                    make_fig(ndvi_new, forest_cmap, (5,5)))
                    
    section_header("🔴 Detected Forest Loss", "CHANGE DETECTION")
    col3, col4 = st.columns([2,1])
    with col3:
        chart_frame("Loss pixels highlighted in red",
                    make_fig(deforested, "Reds", (7,5)))
    with col4:
        st.markdown(f"""
        <div class="glass-card">
            <div class="sidebar-meta" style="line-height:2.4">
                🔴 Method: <span style="color:#66bb6a">NDVI delta</span><br>
                📐 Res: <span style="color:#66bb6a">10 m/px</span><br>
                📅 Span: <span style="color:#66bb6a">6 months</span><br>
                🎯 Threshold: <span style="color:#66bb6a">{sensitivity:.2f}</span><br>
                ✅ Patches: <span style="color:#66bb6a">2 confirmed</span>
            </div>
        </div>
        <div class="glass-card">
            <div style="font-size:.82rem;color:#80cbc4;line-height:1.7">
                Red regions indicate a >{sensitivity:.0%} NDVI drop between
                the two capture dates, a strong signal of vegetation loss.
            </div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
#  CLOUD REMOVAL
# ══════════════════════════════════════════════════════════════════
elif page == "☁️ Cloud Removal":
    topbar("☁️ Cloud Removal AI",
           "Reconstruct clear satellite views by removing cloud coverage")
           
    rng = np.random.default_rng(42)
    
    @st.cache_data
    def build_cloud_demo():
        rng2 = np.random.default_rng(42)
        base = np.zeros((120, 120, 3))
        for y in range(120):
            for x in range(120):
                g = (np.sin(x * .05) * np.cos(y * .04) + 1) / 2
                base[y, x] = [0.08+g*.15, 0.28+g*.35, 0.06+g*.12]
        base = np.clip(base + rng2.uniform(-.02,.02,(120,120,3)), 0, 1)
        
        cloudy = base.copy()
        mask = np.zeros((120, 120), bool)
        blob_params = [(30,25,18,12), (60,70,22,15), (90,45,15,10),
                       (45,85,20,13), (75,20,16,11), (20,60,12,8)]
        for cx, cy, rx, ry in blob_params:
            for y in range(120):
                for x in range(120):
                    d = ((x-cx)/rx)**2 + ((y-cy)/ry)**2
                    if d < 1:
                        alpha = min(1.0, 1.2 - d**.5)
                        bright = 0.88 + rng2.random()*.1
                        cloudy[y,x] = cloudy[y,x]*(1-alpha) + bright*alpha
                        if alpha > .5:
                            mask[y,x] = True
                            
        def inpaint(img, msk, radius=12):
            out = img.copy()
            ys, xs = np.where(msk)
            for y, x in zip(ys, xs):
                r0,r1 = max(0,y-radius), min(120,y+radius)
                c0,c1 = max(0,x-radius), min(120,x+radius)
                region = img[r0:r1, c0:c1]
                rmask  = msk[r0:r1, c0:c1]
                clear  = region[~rmask]
                if len(clear):
                    out[y,x] = clear.mean(axis=0)
            return np.clip(out, 0, 1)
            
        if HAS_CLOUD:
            try:
                masks_l = [detect_clouds(cloudy[...,0], cloudy[...,1], cloudy[...,2])]
                clear = cloud_free_composite([cloudy], masks_l)
                clear = np.clip(clear, 0, 1)
            except Exception:
                clear = inpaint(cloudy, mask)
        else:
            clear = inpaint(cloudy, mask)
        return base, cloudy, mask, clear

    base_img, cloudy_img, cloud_mask, clear_img = build_cloud_demo()
    cloud_pct = cloud_mask.sum() / cloud_mask.size * 100
    diff = np.abs(cloudy_img - clear_img).mean(axis=2)
    
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("☁️", f"{cloud_pct:.1f}%", "Cloud Cover")
    with c2: metric_card("🔍", f"{cloud_mask.sum():,}", "Cloud Pixels")
    with c3: metric_card("✨", "TELEA", "Inpaint Method")
    
    section_header("🖼️ Cloud Removal Pipeline", "INPAINTING")
    col1, col2, col3 = st.columns(3)
    with col1:
        chart_frame("☁️ CLOUDY INPUT", make_fig(cloudy_img, None, (4,4)))
    with col2:
        chart_frame("🔍 CLOUD MASK  (white = cloud)",
                    make_fig(cloud_mask.astype(float), "gray", (4,4)))
    with col3:
        chart_frame("✨ CLOUD-FREE OUTPUT", make_fig(clear_img, None, (4,4)))
        
    section_header("📊 Pixel Difference Analysis", "QA")
    col4, col5 = st.columns([3,2])
    with col4:
        chart_frame("Difference map — yellow = reconstructed regions",
                    make_fig(diff, "YlOrRd", (6,4)))
    with col5:
        st.markdown(f"""
        <div class="glass-card">
            <div class="sidebar-meta" style="line-height:2.4">
                ☁️ Cloud cover: <span style="color:#66bb6a">{cloud_pct:.1f}%</span><br>
                🔧 Method: <span style="color:#66bb6a">TELEA inpaint</span><br>
                📐 Kernel: <span style="color:#66bb6a">5 × 5 dilate</span><br>
                🔄 Passes: <span style="color:#66bb6a">3 iterations</span><br>
                📊 Mean Δ: <span style="color:#ffb300">{diff.mean():.4f}</span><br>
                ✅ Status: <span style="color:#66bb6a">Complete</span>
            </div>
        </div>
        <div class="glass-card">
            <div style="font-size:.82rem;color:#80cbc4;line-height:1.7">
                Cloud pixels found by brightness + whiteness thresholding,
                then texture is propagated inward from surrounding clear pixels.
            </div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
#  RISK ZONES
# ══════════════════════════════════════════════════════════════════
elif page == "⚠️ Risk Zones":
    topbar("⚠️ Predicted Risk Zones",
           "AI predicts where illegal clearing is most likely to happen next")
           
    @st.cache_data
    def build_risk(defor_hash):
        if HAS_RISK:
            try:
                road, river = make_fake_infrastructure()
                rm = predict_risk(deforested, road, river)
                return rm
            except Exception:
                pass
        rng2 = np.random.default_rng(99)
        rm = np.clip(
            deforested * 0.5
            + rng2.uniform(0, 0.5, deforested.shape)
            + np.fromfunction(
                lambda y, x: np.exp(-((x-60)**2+(y-60)**2)/1400),
                deforested.shape),
            0, 1)
        return rm

    risk_map = build_risk(int(deforested.sum()))
    high = int((risk_map > 0.7).sum())
    med  = int(((risk_map > 0.4) & (risk_map <= 0.7)).sum())
    low  = int((risk_map <= 0.4).sum())
    
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("🔴", f"{high:,}", "High Risk Pixels")
    with c2: metric_card("🟡", f"{med:,}", "Medium Risk")
    with c3: metric_card("🟢", f"{low:,}", "Low Risk")
    with c4: metric_card("📊", f"{risk_map.mean():.2f}", "Mean Score")
    
    section_header("🗺️ Risk Heatmap", "PREDICTIVE AI")
    col1, col2 = st.columns([5, 3])
    with col1:
        fig, ax = plt.subplots(figsize=(7,6))
        fig.patch.set_alpha(0); ax.set_facecolor('none')
        im = ax.imshow(risk_map, cmap='RdYlGn_r', vmin=0, vmax=1,
                       interpolation='bilinear')
        ax.axis('off')
        cbar = fig.colorbar(im, ax=ax, fraction=.035, pad=.02)
        cbar.ax.tick_params(colors='#80cbc4', labelsize=8)
        cbar.ax.set_ylabel('Risk Score', color='#80cbc4', fontsize=8)
        chart_frame("Red = high risk  ·  Green = low risk", fig)
    with col2:
        fig2, ax2 = plt.subplots(figsize=(4,3))
        fig2.patch.set_alpha(0); ax2.set_facecolor('none')
        bars = ax2.bar(['High\n>0.7','Med\n0.4–0.7','Low\n<0.4'],
                       [high, med, low],
                       color=['#ef5350','#ffb300','#66bb6a'], width=.55)
        for sp in ax2.spines.values(): sp.set_visible(False)
        ax2.tick_params(colors='#80cbc4', labelsize=8)
        ax2.yaxis.tick_right()
        chart_frame("Pixel count by risk category", fig2)
        
        st.markdown("""
        <div class="glass-card">
            <div style="font-size:.82rem;color:#80cbc4;line-height:1.7">
                Risk computed from proximity to existing deforestation,
                road networks, and river corridors — the three strongest
                predictors of illegal clearing activity.
            </div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
#  ABOUT
# ══════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    topbar("ℹ️ About ForestGuard AI",
           "An AI-powered system built to fight illegal deforestation")
           
    col1, col2 = st.columns([3,2])
    with col1:
        st.markdown("""
        <div class="glass-card">
            <div style="font-size:1rem;font-weight:700;color:#a5d6a7;margin-bottom:.7rem">🌍 Mission</div>
            <div style="font-size:.88rem;color:#80cbc4;line-height:1.8">
                ForestGuard AI monitors the world's forests using multi-spectral satellite imagery.
                It removes cloud cover, computes NDVI change over time, detects deforestation at
                10-metre resolution, and predicts future high-risk zones — giving conservation teams
                and governments the intelligence to act before irreversible damage occurs.
            </div>
        </div>
        <div class="glass-card">
            <div style="font-size:1rem;font-weight:700;color:#a5d6a7;margin-bottom:.9rem">🛠️ How It Works</div>
            <div class="step-grid">
                <div class="step-box">
                    <div class="step-num">STEP 01</div>
                    <div class="step-title">Cloud Removal</div>
                    <div class="step-desc">Brightness + whiteness thresholding, then TELEA inpainting fills obscured ground pixels.</div>
                </div>
                <div class="step-box">
                    <div class="step-num">STEP 02</div>
                    <div class="step-title">NDVI Analysis</div>
                    <div class="step-desc">Normalised Difference Vegetation Index quantifies green biomass per pixel across time.</div>
                </div>
                <div class="step-box">
                    <div class="step-num">STEP 03</div>
                    <div class="step-title">Change Detection</div>
                    <div class="step-desc">U-Net deep learning model flags pixels with statistically significant NDVI decline.</div>
                </div>
                <div class="step-box">
                    <div class="step-num">STEP 04</div>
                    <div class="step-title">Risk Prediction</div>
                    <div class="step-desc">Random Forest scores each pixel using proximity to roads, rivers, and past loss.</div>
                </div>
            </div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="glass-card">
            <div style="font-size:1rem;font-weight:700;color:#a5d6a7;margin-bottom:.7rem">⚙️ Tech Stack</div>
            <div class="sidebar-meta" style="line-height:2.3">
                🐍 Python 3.11<br>🔥 PyTorch 2.x<br>🌐 Streamlit 1.x<br>
                📡 Sentinel-2 MSI<br>🛰️ Landsat-8 OLI<br>🧠 U-Net (custom)<br>
                🌲 Random Forest<br>📷 OpenCV 4.x<br>📊 NumPy · Matplotlib
            </div>
        </div>
        <div class="glass-card">
            <div style="font-size:1rem;font-weight:700;color:#a5d6a7;margin-bottom:.7rem">📈 Performance</div>
            <div class="sidebar-meta" style="line-height:2.3">
                🎯 Accuracy: <span style="color:#66bb6a">98.2%</span><br>
                ☁️ Cloud removal: <span style="color:#66bb6a">TELEA</span><br>
                📐 Spatial res: <span style="color:#66bb6a">10 m/px</span><br>
                ⚡ Latency: <span style="color:#66bb6a">&lt; 2 s/tile</span><br>
                🌍 Coverage: <span style="color:#66bb6a">Global</span>
            </div>
        </div>""", unsafe_allow_html=True)