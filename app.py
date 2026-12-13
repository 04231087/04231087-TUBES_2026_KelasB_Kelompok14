"""EEG Eye-State Intelligent Monitoring — Dashboard Streamlit (Kelompok 14)

Pipeline: UCI EEG Eye State -> preprocessing -> GA (seleksi channel) -> PSO (hyperparameter)
          -> LSTM -> Fuzzy Mamdani.
Semua angka dibaca dari folder `artifacts/` (isi ZIP hasil notebook Colab).
"""
import glob
import html
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from fuzzy import IN_MF, OUT_MF, OUT_NAMES, RULES, U, fuzzy_infer, rolling_ratio
from pipeline import FEATURES, FS, TARGET, load_json, predict, split_segments

BASE = Path(__file__).parent
KEY_FILES = ["final_config.json", "model_A_baseline.json", "final_model.keras", "eeg_eye_state.csv"]


def find_artifacts():
    """Cari folder hasil notebook di mana pun dalam repo: artifacts/, root, subfolder, atau di dalam file .zip."""
    if os.environ.get("EEG_ARTIFACTS"):
        return Path(os.environ["EEG_ARTIFACTS"]), "EEG_ARTIFACTS"
    for cand in [BASE / "artifacts", BASE]:
        if any((cand / k).exists() for k in KEY_FILES):
            return cand, "folder"
    skip = (".git", ".venv", "venv", "__pycache__", "site-packages")
    for k in KEY_FILES:
        hits = sorted((p for p in BASE.rglob(k) if not any(s in p.parts for s in skip)), key=lambda p: len(p.parts))
        if hits:
            return hits[0].parent, "folder"
    import tempfile
    import zipfile
    for z in sorted(BASE.rglob("*.zip")):
        try:
            with zipfile.ZipFile(z) as zf:
                if any(n.endswith(tuple(KEY_FILES)) for n in zf.namelist()):
                    dest = Path(tempfile.gettempdir()) / f"eeg_art_{z.stem}"
                    if not dest.exists():
                        zf.extractall(dest)
                    for k in KEY_FILES:
                        hits = sorted(dest.rglob(k), key=lambda p: len(p.parts))
                        if hits:
                            return hits[0].parent, f"zip: {z.relative_to(BASE)}"
        except zipfile.BadZipFile:
            continue
    return BASE / "artifacts", "tidak ditemukan"


ART, ART_SRC = find_artifacts()
STATE_COLOR = {"Awake": "#10b981", "Transition": "#f59e0b", "Drowsiness Indication": "#ef4444"}
STATE_ICON = {"Awake": "😊", "Transition": "😐", "Drowsiness Indication": "😴"}
PALETTE = ["#0f766e", "#6366f1", "#f59e0b", "#ef4444", "#0ea5e9", "#a855f7"]
MODEL_FILES = {
    "A Baseline LSTM": "model_A_baseline.json",
    "B GA + LSTM": "model_B_ga.json",
    "C PSO + LSTM": "model_C_pso.json",
    "D GA + PSO + LSTM": "model_D_ga_pso.json",
}
# posisi elektroda Emotiv (sistem 10-20, tampak atas, hidung di atas)
ELECTRODES = {"AF3": (-.27, .78), "AF4": (.27, .78), "F7": (-.68, .52), "F8": (.68, .52), "F3": (-.36, .5),
              "F4": (.36, .5), "FC5": (-.58, .22), "FC6": (.58, .22), "T7": (-.88, 0), "T8": (.88, 0),
              "P7": (-.68, -.52), "P8": (.68, -.52), "O1": (-.27, -.84), "O2": (.27, -.84)}

st.set_page_config(page_title="EEG Eye-State Monitoring", page_icon="🧠", layout="wide")

# ----------------------------------------------------------------- gaya visual
pio.templates["eeg"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#1e293b"),
    colorway=PALETTE, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"), yaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"),
    title=dict(font=dict(size=15, color="#0f172a")), margin=dict(l=10, r=10, t=48, b=10),
    hoverlabel=dict(bgcolor="white", font_size=12), legend=dict(bgcolor="rgba(0,0,0,0)")))
pio.templates.default = "plotly_white+eeg"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText { font-family: 'Inter', 'Segoe UI', sans-serif; }
.block-container { padding-top: 2.8rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.02em; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a 0%, #134e4a 100%); }
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] [data-baseweb="radio"] div:first-child { border-color: #5eead4 !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] { background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12); border-radius: 12px; }
.hero { background: linear-gradient(120deg, #0f766e 0%, #0e7490 45%, #4f46e5 100%); color: #fff;
        border-radius: 18px; padding: 26px 30px; margin-bottom: 18px; box-shadow: 0 10px 30px rgba(15,118,110,.25); }
.hero h1 { color: #fff; font-size: 2rem; font-weight: 800; margin: 0 0 6px 0; padding: 0; }
.hero p { color: rgba(255,255,255,.88); margin: 0; font-size: 1rem; }
.hero .tag { display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.25);
             padding: 3px 10px; border-radius: 999px; font-size: .78rem; margin-right: 6px; margin-bottom: 10px; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 6px 0 18px; }
.kpi { background: #fff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 16px 18px;
       box-shadow: 0 1px 3px rgba(15,23,42,.06); position: relative; overflow: hidden; }
.kpi:before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--c, #0f766e); }
.kpi .lbl { font-size: .78rem; color: #64748b; text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }
.kpi .val { font-size: 1.75rem; font-weight: 800; color: #0f172a; margin-top: 4px; line-height: 1.15; }
.kpi .sub { font-size: .82rem; color: #64748b; margin-top: 4px; }
.sec { display: flex; align-items: baseline; gap: 10px; margin: 22px 0 6px; }
.sec .t { font-size: 1.2rem; font-weight: 700; color: #0f172a; }
.sec span { color: #64748b; font-size: .9rem; }
.pipe { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 4px 0 14px; }
.pipe .step { background: #f0fdfa; border: 1px solid #99f6e4; color: #115e59; padding: 8px 14px; border-radius: 12px;
              font-weight: 600; font-size: .88rem; }
.pipe .arr { color: #94a3b8; font-weight: 700; }
.status { border-radius: 16px; padding: 18px 20px; color: #fff; box-shadow: 0 6px 18px rgba(0,0,0,.12); }
.status .s1 { font-size: .8rem; opacity: .9; text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }
.status .s2 { font-size: 1.6rem; font-weight: 800; margin-top: 2px; }
.badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .8rem; font-weight: 600; color: #fff; }
div[data-testid="stTabs"] button[role="tab"] { font-weight: 600; }
.stDownloadButton button, .stButton button { border-radius: 10px; font-weight: 600; }
.foot { color: #94a3b8; font-size: .8rem; text-align: center; margin-top: 30px; }
</style>
""", unsafe_allow_html=True)


def esc(x):
    return html.escape(str(x))


def hero(title, subtitle, tags=()):
    t = "".join(f"<span class='tag'>{esc(x)}</span>" for x in tags)
    st.markdown(f"<div class='hero'>{t}<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>", unsafe_allow_html=True)


def kpis(items):
    """items: list of (label, value, sub, color)."""
    cards = "".join(f"<div class='kpi' style='--c:{c}'><div class='lbl'>{esc(l)}</div><div class='val'>{esc(v)}</div>"
                    f"<div class='sub'>{esc(s)}</div></div>" for l, v, s, c in items)
    st.markdown(f"<div class='kpis'>{cards}</div>", unsafe_allow_html=True)


def section(title, subtitle=""):
    st.markdown(f"<div class='sec'><div class='t'>{esc(title)}</div><span>{esc(subtitle)}</span></div>", unsafe_allow_html=True)


def status_card(status, score):
    c = STATE_COLOR[status]
    st.markdown(f"<div class='status' style='background:linear-gradient(135deg,{c},{c}cc)'>"
                f"<div class='s1'>Status saat ini</div><div class='s2'>{STATE_ICON[status]} {esc(status)}</div>"
                f"<div class='s1' style='margin-top:6px'>Skor fuzzy {score:.1f} / 100</div></div>", unsafe_allow_html=True)


def gauge(score, height=230):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=float(score), number=dict(suffix=" / 100", font=dict(size=24)),
        gauge=dict(axis=dict(range=[0, 100], tickwidth=1), bar=dict(color="#0f172a", thickness=0.25),
                   steps=[dict(range=[0, 35], color="#d1fae5"), dict(range=[35, 65], color="#fef3c7"),
                          dict(range=[65, 100], color="#fee2e2")])))
    fig.update_layout(height=height, margin=dict(l=40, r=40, t=30, b=20))
    return fig


def head_map(selected):
    """Peta kulit kepala tampak atas: channel terpilih diberi warna."""
    th = np.linspace(0, 2 * np.pi, 200)
    fig = go.Figure()
    fig.add_scatter(x=np.cos(th), y=np.sin(th), mode="lines", line=dict(color="#94a3b8", width=2), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[-.12, 0, .12], y=[.99, 1.13, .99], mode="lines", line=dict(color="#94a3b8", width=2), hoverinfo="skip", showlegend=False)
    for side in (-1, 1):
        fig.add_scatter(x=[side * 1.0, side * 1.07, side * 1.07, side * 1.0], y=[.15, .1, -.1, -.15], mode="lines",
                        line=dict(color="#94a3b8", width=2), hoverinfo="skip", showlegend=False)
    for on, name, color in [(True, "Dipakai model", "#0f766e"), (False, "Dieliminasi", "#cbd5e1")]:
        ch = [c for c in FEATURES if (c in selected) == on]
        fig.add_scatter(x=[ELECTRODES[c][0] for c in ch], y=[ELECTRODES[c][1] for c in ch], mode="markers+text",
                        text=ch, textposition="middle center", name=name,
                        textfont=dict(color="white" if on else "#475569", size=11),
                        marker=dict(size=40, color=color, line=dict(color="white", width=2)),
                        hovertemplate="%{text}<extra>" + name + "</extra>")
    fig.update_layout(height=380, showlegend=True, legend=dict(orientation="h", y=-0.04, x=0.5, xanchor="center"),
                      xaxis=dict(visible=False, range=[-1.25, 1.25]),
                      yaxis=dict(visible=False, range=[-1.2, 1.25], scaleanchor="x"), margin=dict(l=0, r=0, t=10, b=0))
    return fig


# ----------------------------------------------------------------- loaders
@st.cache_data
def J(name):
    return load_json(ART / name)


@st.cache_data
def runs(pattern):
    return [load_json(p) for p in sorted(glob.glob(str(ART / pattern)))]


@st.cache_data
def dataset():
    p = ART / "eeg_eye_state.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_resource
def model():
    p = ART / "final_model.keras"
    if not p.exists():
        return None
    from tensorflow import keras  # import lambat -> hanya saat dibutuhkan
    return keras.models.load_model(p)


def metric_stats(res):
    out = {}
    for k in ["accuracy", "precision", "recall", "f1"]:
        v = [r[k] for r in res]
        out[k] = (float(np.mean(v)), float(np.std(v)))
    return out


def need(*files):
    missing = [f for f in files if not (ART / f).exists()]
    if missing:
        st.warning("File berikut belum ada di folder `artifacts/`: " + ", ".join(f"`{m}`" for m in missing)
                   + ". Salin isi ZIP hasil notebook ke folder tersebut.")
        return False
    return True


def explain(text, title="Penjelasan"):
    """Kotak penjelasan di bawah grafik/tabel. text boleh berisi **tebal**."""
    import re
    body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(text)).replace("\n", "<br>")
    st.markdown(f"<div class='exp'><div class='et'>💡 {esc(title)}</div>{body}</div>", unsafe_allow_html=True)


STATE_INFO = {
    "Awake": dict(rng="0 – 35", cond="p_closed rendah (≤ 0,3) dan closed_ratio rendah–sedang",
                  arti="Mata terbuka secara konsisten. LSTM yakin mata terbuka dan dalam ±1 detik terakhir "
                       "hampir tidak ada prediksi mata tertutup. Pengguna dianggap terjaga/waspada."),
    "Transition": dict(rng="35 – 65", cond="kedua input sedang (≈ 0,5), atau satu tinggi dan satu rendah",
                       arti="Kondisi peralihan atau sinyal campuran: kedipan, mata mulai terpejam, atau baru terbuka "
                            "kembali. LSTM dan riwayat 1 detik belum sepakat, sehingga sistem belum memutuskan."),
    "Drowsiness Indication": dict(rng="65 – 100", cond="p_closed tinggi (≥ 0,7) dan closed_ratio sedang–tinggi",
                                  arti="Mata tertutup secara konsisten selama ±1 detik, bukan sekadar kedipan. "
                                       "Ini indikasi kantuk, bukan diagnosis medis."),
}


def state_cards():
    cols = st.columns(3)
    for col, (s, d) in zip(cols, STATE_INFO.items()):
        c = STATE_COLOR[s]
        col.markdown(
            f"<div class='scard' style='border-top:6px solid {c}'><div class='sh' style='color:{c}'>{STATE_ICON[s]} {esc(s)}</div>"
            f"<div class='sr'>Skor fuzzy <b>{d['rng']}</b></div><div class='sc'><b>Kapan:</b> {esc(d['cond'])}</div>"
            f"<div class='sa'>{esc(d['arti'])}</div></div>", unsafe_allow_html=True)


def rule_matrix():
    """Basis aturan 3×3 sebagai matriks berwarna."""
    lv = ["Low", "Medium", "High"]
    code = {s: i for i, s in enumerate(OUT_NAMES)}
    z = [[0] * 3 for _ in range(3)]
    txt = [[""] * 3 for _ in range(3)]
    for a, b, o in RULES:
        z[lv.index(b)][lv.index(a)] = code[o]
        txt[lv.index(b)][lv.index(a)] = o.replace(" Indication", "")
    cs = [[0, STATE_COLOR["Awake"]], [.33, STATE_COLOR["Awake"]], [.34, STATE_COLOR["Transition"]],
          [.66, STATE_COLOR["Transition"]], [.67, STATE_COLOR["Drowsiness Indication"]], [1, STATE_COLOR["Drowsiness Indication"]]]
    fig = go.Figure(go.Heatmap(z=z, x=lv, y=lv, text=txt, texttemplate="%{text}", textfont=dict(color="white", size=14),
                               colorscale=cs, zmin=0, zmax=2, showscale=False, xgap=4, ygap=4,
                               hovertemplate="p_closed %{x} · closed_ratio %{y} → %{text}<extra></extra>"))
    fig.update_layout(height=330, xaxis_title="p_closed (keyakinan LSTM saat ini)",
                      yaxis_title="closed_ratio (riwayat ±1 detik)", title="Matriks aturan: IF p_closed AND closed_ratio THEN status")
    return fig


ARCH_INFO = {
    "lstm": ("LSTM", "LSTM → Dropout → Dense 16 → Dense 1",
             "Satu lapis LSTM membaca jendela sinyal langkah demi langkah dan menyimpan ringkasannya di sel memori.",
             "Paling sederhana, cepat dilatih, parameter sedikit sehingga tidak mudah overfit.",
             "Hanya satu tingkat pola waktu."),
    "stacked": ("Stacked LSTM", "LSTM → Dropout → LSTM (½ unit) → Dropout → Dense 16 → Dense 1",
                "Lapis LSTM pertama mengeluarkan urutan penuh; lapis kedua mempelajari pola dari pola (bertingkat).",
                "Dapat menangkap pola waktu yang lebih kompleks.",
                "Parameter lebih banyak, lebih lambat, lebih mudah overfit pada data kecil."),
    "bilstm": ("BiLSTM", "Bidirectional(LSTM) → Dropout → Dense 16 → Dense 1",
               "Dua LSTM membaca jendela dari depan ke belakang dan dari belakang ke depan, lalu digabung.",
               "Memakai konteks dari kedua arah di dalam jendela.",
               "Parameter dua kali LSTM; pada pemakaian real-time arah 'belakang' hanya mencakup isi jendela."),
    "cnnlstm": ("CNN-LSTM", "Conv1D (32 filter, kernel 3) → LSTM → Dropout → Dense 16 → Dense 1",
                "Konvolusi 1D mengekstrak pola lokal (3 langkah) dari semua channel, lalu LSTM membaca urutan pola itu.",
                "Menyaring derau dan pola pendek sebelum masuk LSTM.",
                "Menambah hyperparameter (filter, kernel) yang tidak dioptimasi PSO."),
}

# arti nama channel Emotiv (sistem 10-20): huruf = area otak, angka ganjil = kiri, genap = kanan
CHANNEL_INFO = {
    "AF3": ("Anterior frontal", "kiri", "Dahi, tepat di atas mata kiri", "Perhatian dan kognisi; sangat peka artefak kedipan mata"),
    "F7": ("Frontal lateral", "kiri", "Dahi samping kiri, dekat pelipis", "Bahasa; menangkap gerakan mata ke samping"),
    "F3": ("Frontal", "kiri", "Dahi kiri", "Perencanaan dan pengambilan keputusan"),
    "FC5": ("Fronto-central", "kiri", "Antara dahi dan ubun-ubun, kiri", "Motorik dan bahasa"),
    "T7": ("Temporal", "kiri", "Atas telinga kiri", "Pendengaran dan memori; peka artefak otot rahang"),
    "P7": ("Parietal", "kiri", "Belakang-samping kepala kiri", "Integrasi sensorik dan visual; ritme alfa"),
    "O1": ("Oksipital", "kiri", "Belakang kepala kiri", "Korteks visual; ritme alfa paling kuat saat mata tertutup"),
    "O2": ("Oksipital", "kanan", "Belakang kepala kanan", "Korteks visual; ritme alfa paling kuat saat mata tertutup"),
    "P8": ("Parietal", "kanan", "Belakang-samping kepala kanan", "Integrasi sensorik dan visual; ritme alfa"),
    "T8": ("Temporal", "kanan", "Atas telinga kanan", "Pendengaran dan memori; peka artefak otot rahang"),
    "FC6": ("Fronto-central", "kanan", "Antara dahi dan ubun-ubun, kanan", "Motorik"),
    "F4": ("Frontal", "kanan", "Dahi kanan", "Perencanaan dan emosi"),
    "F8": ("Frontal lateral", "kanan", "Dahi samping kanan, dekat pelipis", "Menangkap gerakan mata ke samping"),
    "AF4": ("Anterior frontal", "kanan", "Dahi, tepat di atas mata kanan", "Perhatian; sangat peka artefak kedipan mata"),
}


def channel_table(selected=None):
    rows = []
    for c in FEATURES:
        area, side, loc, fn = CHANNEL_INFO[c]
        r = {"Channel": c, "Area otak": area, "Sisi": side, "Letak di kepala": loc, "Fungsi / yang ditangkap": fn}
        if selected is not None:
            r = {"Status GA": "✅ dipakai" if c in selected else "❌ dieliminasi", **r}
        rows.append(r)
    return pd.DataFrame(rows)


def arch_analysis(ad):
    """Analisis otomatis perbandingan 4 pemodelan dari arch_comparison.csv."""
    bv = ad.sort_values("val_f1_m", ascending=False).iloc[0]
    bt = ad.sort_values("f1_m", ascending=False).iloc[0]
    st_ = ad.sort_values("f1_s").iloc[0]
    sm = ad.sort_values("n_params").iloc[0]
    big = ad.sort_values("n_params").iloc[-1]
    gap = (ad.val_f1_m - ad.f1_m)
    g_lo, g_hi = ad.loc[gap.idxmin()], ad.loc[gap.idxmax()]
    lines = [
        f"**Validasi:** {bv.Arsitektur} paling tinggi (F1 {bv.val_f1_m:.4f}), sehingga dipilih sebagai model final.",
        f"**Uji (test):** {bt.Arsitektur} paling tinggi (F1 {bt.f1_m:.4f} ± {bt.f1_s:.4f})."
        + (" Model terbaik di validasi juga terbaik di test." if bv.key == bt.key else
           " Juara validasi dan juara test berbeda, tanda bahwa data validasi dan test punya karakter berbeda."),
        f"**Stabilitas:** {st_.Arsitektur} paling stabil antar seed (std F1 test {st_.f1_s:.4f}).",
        f"**Kompleksitas:** {sm.Arsitektur} paling ringan ({int(sm.n_params):,} parameter), {big.Arsitektur} paling berat "
        f"({int(big.n_params):,}). " + ("Model paling berat tidak memberi F1 test terbaik, jadi tambahan kompleksitas tidak terbayar."
                                         if big.key != bt.key else "Model paling berat juga terbaik di test."),
        f"**Selisih validasi–test:** terkecil {g_lo.Arsitektur} ({gap.min():.3f}), terbesar {g_hi.Arsitektur} ({gap.max():.3f}). "
        "Semua selisih besar, sehingga masalah utamanya adalah pergeseran proporsi kelas di data test, bukan arsitektur.",
    ]
    return "\n".join(lines)



@st.cache_resource
def load_keras(name):
    p = ART / name
    if not p.exists():
        return None
    from tensorflow import keras
    return keras.models.load_model(p)


def final_choice():
    """Model final: arsitektur terbaik hasil Bagian 10b jika ada, jika tidak Model D."""
    ab = J("arch_best_config.json")
    if ab and (ART / f"arch_{ab['arch']}.keras").exists():
        return f"{ab['arch_name']} (GA + PSO, terbaik dari 4 arsitektur)", f"arch_{ab['arch']}.keras", ab
    return "Model D: GA + PSO + LSTM", "final_model.keras", J("final_config.json")


# ----------------------------------------------------------------- sidebar
st.markdown("""<style>
.exp { background:#f8fafc; border:1px solid #e2e8f0; border-left:5px solid #0ea5e9; border-radius:12px;
       padding:12px 16px; margin:4px 0 16px; color:#334155; font-size:.92rem; line-height:1.55; }
.exp .et { font-weight:700; color:#0c4a6e; margin-bottom:4px; }
.scard { background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:14px 16px; height:100%;
         box-shadow:0 1px 3px rgba(15,23,42,.06); }
.scard .sh { font-size:1.15rem; font-weight:800; }
.scard .sr { font-size:.85rem; color:#475569; margin:4px 0 8px; }
.scard .sc { font-size:.86rem; color:#0f172a; margin-bottom:6px; }
.scard .sa { font-size:.86rem; color:#475569; line-height:1.5; }
.stepno { display:inline-block; background:#0f766e; color:#fff; border-radius:999px; padding:1px 9px; font-size:.75rem;
          font-weight:700; margin-right:6px; }
</style>""", unsafe_allow_html=True)

st.sidebar.markdown("## 🧠 EEG Eye-State")
st.sidebar.caption("Kelompok 14 · GA + PSO + LSTM → keputusan Fuzzy")
PAGES = ["🏠 Ringkasan", "① Data EEG", "② Seleksi Channel (GA)", "③ Eliminasi Channel", "④ Optimasi PSO · 4 Pemodelan",
         "⑤ Uji Model", "⑥ Keputusan Fuzzy", "⑦ Monitoring"]
page = st.sidebar.radio("Halaman", PAGES, label_visibility="collapsed").split(" ", 1)[1]
st.sidebar.caption("Urutan mengikuti tahap pengujian: data → seleksi → eliminasi → optimasi → uji → keputusan fuzzy.")
cfg = J("final_config.json")
FINAL_NAME, FINAL_FILE, FINAL_CFG = final_choice()
info = J("run_info.json") or {}
SPLIT = dict(mode=info.get("split_mode", "kronologis"), n_blocks=info.get("n_blocks", 10))
st.sidebar.markdown("---")
with st.sidebar.expander("Status artefak", expanded=ART_SRC == "tidak ditemukan"):
    try:
        st.caption(f"Folder dibaca: `{ART.relative_to(BASE) if ART.is_relative_to(BASE) else ART}` ({ART_SRC})")
    except Exception:
        st.caption(f"Folder dibaca: `{ART}`")
    if ART_SRC == "tidak ditemukan":
        top = sorted(p.name + ("/" if p.is_dir() else "") for p in BASE.iterdir() if not p.name.startswith("."))
        st.caption("Isi repo yang terlihat oleh app: " + ", ".join(top))
    for f in ["final_model.keras", "final_config.json", "preprocessor.json", "eeg_eye_state.csv",
              *MODEL_FILES.values(), "model_E_fuzzy.json", "arch_comparison.csv", "arch_best_config.json"]:
        st.write(("✅ " if (ART / f).exists() else "❌ ") + f)
st.sidebar.caption("⚠️ Untuk riset/edukasi, bukan alat diagnosis medis.")


# ================================================================= RINGKASAN
if page == "Ringkasan":
    hero("EEG Eye-State Intelligent Monitoring",
         "Machine learning mendeteksi mata terbuka/tertutup dari EEG; Fuzzy Mamdani mengambil keputusan status akhir.",
         ["Dataset UCI EEG Eye State", "Kelompok 14"])
    st.markdown("<div class='pipe'>" + "<span class='arr'>→</span>".join(
        f"<span class='step'>{s}</span>" for s in
        ["📥 Data EEG", "🧬 Seleksi channel (GA)", "✂️ Eliminasi channel", "🐝 PSO · 4 pemodelan LSTM",
         "🧪 Uji model", "🎛️ Fuzzy · keputusan akhir"]) + "</div>", unsafe_allow_html=True)
    explain("Sistem bekerja dua tahap. **Tahap machine learning** (GA → PSO → LSTM) menjawab pertanyaan dasar: "
            "pada setiap langkah waktu, berapa peluang mata tertutup (p_closed)? Label asli dataset hanya dua kelas, "
            "0 = mata terbuka dan 1 = mata tertutup.\n**Tahap keputusan** (Fuzzy Mamdani, paling akhir) menggabungkan "
            "p_closed dengan riwayat ±1 detik terakhir (closed_ratio) menjadi tiga status yang mudah dibaca: "
            "Awake, Transition, dan Drowsiness Indication.", "Alur sistem")

    res = {k: J(v) for k, v in MODEL_FILES.items() if J(v)}
    items = []
    if FINAL_CFG:
        items += [("Model final", FINAL_NAME.split(" (")[0].split(":")[0], FINAL_NAME, "#0f766e"),
                  ("Channel terpilih GA", f"{len(FINAL_CFG['features'])} / 14", ", ".join(FINAL_CFG["features"]), "#6366f1"),
                  ("Jendela · unit", f"{FINAL_CFG['seq_len']} · {FINAL_CFG['units']}", "hasil optimasi PSO", "#0ea5e9"),
                  ("Dropout · learning rate", f"{FINAL_CFG['dropout']} · {FINAL_CFG['lr']:.1e}", "hasil optimasi PSO", "#f59e0b")]
    if items:
        kpis(items)

    section("Tiga status keputusan fuzzy", "dasar klasifikasi status")
    state_cards()
    explain("Ketiga status **bukan label dari dataset**. Dataset hanya memberi label mata terbuka/tertutup. "
            "Status dibentuk dari dua hal yang diamati sistem: (1) seberapa yakin LSTM bahwa mata tertutup saat ini "
            "dan (2) seberapa sering mata diprediksi tertutup selama ±1 detik terakhir. Satu prediksi tertutup tanpa "
            "riwayat (kedipan) menjadi Transition; tertutup yang bertahan menjadi Drowsiness Indication. "
            "Batas skor 35 dan 65 adalah titik potong fungsi keanggotaan output.", "Dasar klasifikasi")

    c1, c2 = st.columns([1, 1.15])
    if FINAL_CFG:
        with c1:
            section("Channel EEG", "posisi elektroda, tampak atas")
            st.plotly_chart(head_map(set(FINAL_CFG["features"])), width="stretch")
    df = dataset()
    with c2:
        if df is not None:
            parts = {k: pd.concat(v) for k, v in split_segments(df, **SPLIT).items()}
            section(f"Split {SPLIT['mode']} 70 / 15 / 15", "proporsi mata tertutup per split")
            sp = pd.DataFrame([{"Split": k, "Sampel": len(v), "Mata tertutup": v[TARGET].mean()} for k, v in parts.items()])
            fig = go.Figure()
            fig.add_bar(x=sp.Split, y=sp["Mata tertutup"], marker_color=["#0f766e", "#0ea5e9", "#f59e0b"],
                        text=[f"{x:.1%}" for x in sp["Mata tertutup"]], textposition="outside",
                        customdata=sp.Sampel, hovertemplate="%{x}: %{y:.1%} dari %{customdata:,} sampel<extra></extra>")
            fig.update_layout(height=330, yaxis=dict(tickformat=".0%", range=[0, max(.7, sp["Mata tertutup"].max() + .1)]))
            st.plotly_chart(fig, width="stretch")
            r_tr, r_va, r_te = (parts[k][TARGET].mean() for k in ["train", "val", "test"])
            explain(f"Data dibagi berurutan waktu: 70% awal untuk train, 15% berikutnya validasi, 15% terakhir test. "
                    f"Proporsi mata tertutup turun dari **{r_tr:.1%}** (train) dan **{r_va:.1%}** (validasi) menjadi "
                    f"**{r_te:.1%}** (test). Perbedaan ini menjadi penyebab utama metrik test jauh di bawah metrik validasi.")



# ================================================================= DATA
elif page == "Data EEG":
    hero("① Data EEG", "Apa isi dataset, apa arti setiap channel, dan bagaimana data disiapkan.",
         ["UCI EEG Eye State", "14 channel", "split kronologis 70/15/15"])
    df = dataset()
    if df is None:
        need("eeg_eye_state.csv"); st.stop()
    kpis([("Sampel", f"{len(df):,}", "baris data = titik waktu", "#0f766e"),
          ("Durasi", f"{len(df) / FS:.0f} detik", "satu rekaman tanpa putus, ≈128 Hz", "#6366f1"),
          ("Channel", "14", "elektroda headset Emotiv", "#0ea5e9"),
          ("Mata tertutup", f"{df[TARGET].mean():.1%}", "dari seluruh sampel", "#f59e0b")])

    section("Isi dataset", "data apa dan menggambarkan apa")
    explain("Dataset berasal dari **satu rekaman EEG tanpa putus selama 117 detik** dari satu orang, memakai headset "
            "Emotiv EEG Neuroheadset (Roesler, 2013). Selama perekaman, mata orang tersebut direkam kamera; label kondisi "
            "mata ditambahkan manual setelah video dianalisis per frame.\n"
            "• **Satu baris** = satu titik waktu (1/128 detik).\n"
            "• **Kolom AF3 … AF4** = tegangan listrik otak (µV) yang terukur pada 14 elektroda di kulit kepala pada titik "
            "waktu itu. Nilainya sekitar 4.000–4.700 karena headset menambahkan tegangan dasar (offset); yang bermakna "
            "adalah naik-turunnya, bukan angka mutlaknya.\n"
            "• **Kolom eyeDetection** = kondisi mata menurut video: 0 = terbuka, 1 = tertutup.\n"
            "Jadi dataset ini menggambarkan **bagaimana aktivitas listrik otak berubah ketika mata dibuka dan ditutup**. "
            "Inilah klasifikasi dasar yang dipelajari model.", "Penjelasan dataset")
    st.dataframe(df.head(6), width="stretch")
    st.caption("Contoh 6 baris pertama: 14 kolom tegangan EEG (µV) dan 1 kolom label.")

    section("Arti nama channel", "sistem penempatan elektroda internasional 10-20")
    c1, c2 = st.columns([1, 1.6])
    with c1:
        st.plotly_chart(head_map(set(FEATURES)), width="stretch")
    with c2:
        explain("Nama channel dibaca dari **huruf** dan **angka**:\n"
                "• Huruf = area otak di bawah elektroda: **AF** anterior frontal (dahi depan), **F** frontal (dahi), "
                "**FC** fronto-central (antara dahi dan ubun-ubun), **T** temporal (samping, atas telinga), "
                "**P** parietal (belakang-atas), **O** oksipital (belakang kepala).\n"
                "• Angka **ganjil = belahan kiri**, **genap = belahan kanan**; makin besar angkanya makin jauh dari garis "
                "tengah kepala. Contoh: O1 = oksipital kiri, O2 = oksipital kanan.\n"
                "• Untuk kondisi mata, dua kelompok paling penting: **oksipital/parietal (O1, O2, P7, P8)** yang "
                "memperlihatkan peningkatan ritme alfa saat mata tertutup, dan **frontal depan (AF3, AF4, F7, F8)** yang "
                "dekat mata sehingga ikut menangkap sinyal kedipan.", "Cara membaca nama channel")
    st.dataframe(channel_table(), hide_index=True, width="stretch")

    section("Sinyal EEG mentah")
    ch = st.multiselect("Channel", FEATURES, default=["O1", "O2", "P7", "P8"])
    a, b = st.slider("Rentang sampel", 0, len(df), (0, min(3000, len(df))), 100)
    seg = df.iloc[a:b]
    if ch:
        clip_med = seg[ch].clip(seg[ch].quantile(.01), seg[ch].quantile(.99), axis=1)
        t = np.arange(a, b) / FS
        fig = go.Figure()
        closed = seg[TARGET].values.astype(bool)
        if closed.any():
            edges = np.flatnonzero(np.diff(np.r_[0, closed.astype(int), 0]))
            for s0, s1 in zip(edges[::2], edges[1::2]):
                fig.add_vrect(x0=t[s0], x1=t[min(s1, len(t) - 1)], fillcolor="#f59e0b", opacity=0.12, line_width=0)
        for c_, col in zip(ch, PALETTE * 3):
            fig.add_scatter(x=t, y=clip_med[c_], name=c_, line=dict(width=1.2, color=col))
        fig.update_layout(height=400, title="Sinyal EEG · area oranye = mata tertutup", xaxis_title="detik",
                          yaxis_title="µV", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
        explain("Area oranye menandai periode mata tertutup menurut video. Perhatikan perubahan level dan pola osilasi "
                "channel oksipital/parietal saat masuk dan keluar area oranye. Perbedaannya halus dan bergantung waktu, "
                "sehingga dibutuhkan model deret waktu (LSTM).")

    section("Pembagian data dan distribusi kelas")
    parts = {k: pd.concat(v) for k, v in split_segments(df, **SPLIT).items()}
    sp = pd.DataFrame([{"Split": k, "Terbuka (0)": int((v[TARGET] == 0).sum()), "Tertutup (1)": int((v[TARGET] == 1).sum())}
                       for k, v in parts.items()])
    fig = px.bar(sp, x="Split", y=["Terbuka (0)", "Tertutup (1)"], barmode="stack", text_auto=True,
                 color_discrete_sequence=["#10b981", "#ef4444"])
    fig.update_layout(height=320, yaxis_title="jumlah sampel", legend_title=None)
    st.plotly_chart(fig, width="stretch")
    te = parts["test"][TARGET]
    explain(f"Train (70% awal) untuk melatih, validasi (15% berikutnya) untuk seleksi channel, PSO, dan memilih model, "
            f"test (15% terakhir) hanya untuk uji akhir. Pembagian tidak diacak agar tidak ada kebocoran data. "
            f"Akibatnya data test hanya berisi **{int(te.sum())} sampel mata tertutup dari {len(te):,}** ({te.mean():.1%}).")

    section("Statistik deskriptif dan preprocessing")
    desc = df[FEATURES].describe().T.round(1)
    st.dataframe(desc, width="stretch")
    mx = desc["max"].idxmax()
    explain(f"Median tiap channel di kisaran ±4.000–4.700 µV, tetapi nilai maksimum beberapa channel sangat ekstrem "
            f"(contoh {mx}: {desc.loc[mx, 'max']:,.0f} µV) akibat artefak rekaman. Karena itu nilai dipotong dengan IQR "
            "(Q1 − 3·IQR sampai Q3 + 3·IQR) lalu distandardisasi; batas dan statistiknya dihitung dari data train saja.")
    imgs = {"eda_boxplot.png": "Kiri: data mentah dengan outlier ekstrem. Kanan: setelah clipping IQR dan standardisasi, "
                               "rentang semua channel sebanding.",
            "eda_corr.png": "Korelasi antar channel setelah preprocessing. Channel yang letaknya berdekatan berkorelasi tinggi "
                            "(informasi ganda); ini alasan seleksi channel di halaman berikutnya.",
            "eda_target.png": "Kiri: jumlah sampel per kelas. Kanan: label sepanjang waktu; mata tertutup muncul sebagai blok "
                              "panjang, bukan acak."}
    for img, txt in imgs.items():
        if (ART / img).exists():
            st.image(str(ART / img), caption=img)
            explain(txt)


# ================================================================= SELEKSI (GA)
elif page == "Seleksi Channel (GA)":
    hero("② Seleksi Channel · Genetic Algorithm", "GA mencari kombinasi channel yang memberi F1 validasi tertinggi "
         "dengan channel sesedikit mungkin.", ["kromosom 14 bit", "5 run independen"])
    explain("Setiap individu adalah kromosom 14 bit, satu bit per channel (urutan AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, "
            "FC6, F4, F8, AF4); bit 1 = channel dipakai. Untuk menilai satu kromosom, LSTM kecil dilatih memakai channel "
            "yang bernilai 1, lalu dihitung:\n**fitness = F1 validasi − 0,02 × (jumlah channel / 14)**\n"
            "Populasi 10, 8 generasi, seleksi turnamen k = 3, crossover uniform 0,8, mutasi 0,08, elitisme 1.", "Cara kerja")
    ga = runs("ga_run_*.json")
    if not ga:
        need("ga_run_0.json"); st.stop()
    best = max(ga, key=lambda r: r["best_fitness"])
    fits = [r["best_fitness"] for r in ga]
    kpis([("Fitness terbaik", f"{best['best_fitness']:.4f}", f"seed {best['seed']}", "#0f766e"),
          ("Rata-rata ± std", f"{np.mean(fits):.4f}", f"± {np.std(fits):.4f} dari {len(ga)} run", "#6366f1"),
          ("Channel run terbaik", f"{sum(best['best_chromosome'])} / 14", "dipakai pada tahap berikutnya", "#f59e0b")])
    H = pd.concat([pd.DataFrame(r["history"]).assign(seed=f"seed {r['seed']}") for r in ga])
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(H, x="gen", y="best", color="seed", markers=True, title="Best fitness per generasi")
                    .update_layout(height=340, legend_title=None), width="stretch")
    c2.plotly_chart(px.line(H, x="gen", y="mean", color="seed", markers=True, title="Mean fitness populasi")
                    .update_layout(height=340, legend_title=None), width="stretch")
    explain(f"Kurva kiri tidak pernah turun karena elitisme menyimpan individu terbaik; kurva yang mendatar berarti GA "
            f"sudah konvergen. Rentang fitness antar seed ({min(fits):.3f}–{max(fits):.3f}) menunjukkan hasil GA "
            f"bergantung pada populasi awal, karena itu diambil run terbaik dari {len(ga)} run.")
    st.dataframe(pd.DataFrame([{"seed": r["seed"], "best fitness": round(r["best_fitness"], 4),
                                "n channel": sum(r["best_chromosome"]),
                                "kromosom": "".join(map(str, r["best_chromosome"])),
                                "channel dipakai": ", ".join(FEATURES[i] for i, b in enumerate(r["best_chromosome"]) if b),
                                "waktu (s)": round(r["time_sec"], 1) if "time_sec" in r else "–"} for r in ga]),
                 hide_index=True, width="stretch")
    explain("Tabel ini adalah hasil seleksi: setiap baris satu run GA dengan kromosom terbaiknya. Channel yang bernilai 0 "
            "pada run terbaik dieliminasi; rinciannya di halaman berikutnya.")


# ================================================================= ELIMINASI
elif page == "Eliminasi Channel":
    hero("③ Eliminasi Channel", "Channel yang tidak dipilih GA dibuang; hanya channel terpilih yang masuk ke model.",
         ["hasil run GA terbaik", "frekuensi 5 run"])
    ga = runs("ga_run_*.json")
    if not ga:
        need("ga_run_0.json"); st.stop()
    best = max(ga, key=lambda r: r["best_fitness"])
    sel = [FEATURES[i] for i, b in enumerate(best["best_chromosome"]) if b]
    elim = [c for c in FEATURES if c not in sel]
    kpis([("Dipakai", f"{len(sel)} channel", ", ".join(sel), "#0f766e"),
          ("Dieliminasi", f"{len(elim)} channel", ", ".join(elim), "#ef4444"),
          ("Pengurangan input", f"{len(elim) / 14:.0%}", "lebih ringan untuk model", "#6366f1")])
    freq = np.sum([r["best_chromosome"] for r in ga], axis=0)
    c3, c4 = st.columns([1, 1.3])
    with c3:
        section("Peta channel setelah eliminasi")
        st.plotly_chart(head_map(set(sel)), width="stretch")
    fq = pd.DataFrame({"Channel": FEATURES, "Dipilih": freq,
                       "Run terbaik": ["dipakai" if b else "dieliminasi" for b in best["best_chromosome"]]})
    c4.plotly_chart(px.bar(fq.sort_values("Dipilih"), x="Dipilih", y="Channel", orientation="h", color="Run terbaik",
                           color_discrete_map={"dipakai": "#0f766e", "dieliminasi": "#cbd5e1"},
                           title=f"Berapa kali tiap channel dipilih ({len(ga)} run)")
                    .update_layout(height=420, legend_title=None), width="stretch")
    top = fq.sort_values("Dipilih", ascending=False).head(4)
    never = fq[fq.Dipilih == 0].Channel.tolist()
    explain("Channel yang paling sering dipilih: " + ", ".join(f"{r.Channel} ({r.Dipilih}×)" for r in top.itertuples())
            + (". Tidak pernah dipilih: " + ", ".join(never) if never else "") +
            ". Channel parietal–oksipital (P7, P8, O1) berkaitan dengan ritme alfa saat mata tertutup; channel frontal "
            "(AF4, F4) dekat mata sehingga ikut menangkap kedipan. Channel yang dieliminasi kemungkinan informasinya sudah "
            "terwakili channel tetangganya (berkorelasi tinggi) atau lebih banyak membawa derau.", "Mengapa channel ini?")
    st.dataframe(channel_table(set(sel)), hide_index=True, width="stretch")

    section("Dampak eliminasi", "Model A (14 channel) vs Model B (channel GA), hyperparameter sama")
    A, B = J("model_A_baseline.json"), J("model_B_ga.json")
    if A and B:
        va = [r.get("val_f1", np.nan) for r in A]; vb = [r.get("val_f1", np.nan) for r in B]
        kpis([("F1 validasi · 14 channel", f"{np.mean(va):.4f}", f"± {np.std(va):.4f}", "#94a3b8"),
              (f"F1 validasi · {len(sel)} channel", f"{np.mean(vb):.4f}", f"± {np.std(vb):.4f}", "#0f766e"),
              ("Perubahan", f"{np.mean(vb) - np.mean(va):+.3f}", "setelah eliminasi", "#f59e0b")])
        explain(f"Dengan {len(elim)} channel dibuang, F1 validasi berubah dari {np.mean(va):.4f} menjadi {np.mean(vb):.4f}. "
                "Artinya eliminasi tidak menghilangkan informasi penting; model justru lebih fokus pada channel yang "
                "relevan. Hasil pada data test dibahas di halaman Uji Model.")


# ================================================================= PSO 4 PEMODELAN
elif page == "Optimasi PSO · 4 Pemodelan":
    hero("④ Optimasi PSO · 4 Pemodelan LSTM", "PSO mencari hyperparameter terbaik untuk empat pemodelan LSTM, "
         "semuanya memakai channel hasil eliminasi.", ["LSTM", "Stacked LSTM", "BiLSTM", "CNN-LSTM"])
    explain("Setiap partikel PSO = satu set hyperparameter: **seq_len** (panjang jendela, 8–48 langkah), **units** "
            "(jumlah neuron LSTM, 8–128), **dropout** (0–0,5), dan **learning rate** (10⁻⁴–10⁻², dicari dalam log10). "
            "Fitness = F1 validasi. 6 partikel × 5 iterasi, w = 0,7, c1 = c2 = 1,5, 5 run independen per pemodelan. "
            "Ruang pencarian sama untuk keempat pemodelan agar perbandingannya adil.", "Cara kerja PSO")
    section("Empat pemodelan yang dibandingkan")
    st.dataframe(pd.DataFrame([{"Pemodelan": n, "Susunan lapisan": s, "Cara kerja": c, "Kelebihan": k, "Kekurangan": w}
                               for n, s, c, k, w in ARCH_INFO.values()]), hide_index=True, width="stretch")
    p = ART / "arch_comparison.csv"
    t1, t2 = st.tabs(["🐝 PSO pada 4 pemodelan", "PSO tahap awal: Model C dan D"])
    with t1:
        if not p.exists():
            st.info("Hasil belum ada. Jalankan **Bagian 10b** di notebook Colab, lalu unggah file `arch_*` ke folder "
                    "`artifacts/`.")
        else:
            ad = pd.read_csv(p)
            c1, c2 = st.columns([1.2, 1])
            Hs = []
            for key in ad.key:
                for f in sorted(glob.glob(str(ART / f"arch_{key}_pso_run_*.json"))):
                    r = load_json(Path(f))
                    Hs.append(pd.DataFrame(r["history"]).assign(Pemodelan=ARCH_INFO[key][0], seed=r["seed"]))
            if Hs:
                H = pd.concat(Hs).groupby(["Pemodelan", "iter"], as_index=False)["gbest"].mean()
                c1.plotly_chart(px.line(H, x="iter", y="gbest", color="Pemodelan", markers=True,
                                        title="Konvergensi PSO (rata-rata antar run)")
                                .update_layout(height=340, legend_title=None, yaxis_title="gbest F1 validasi"),
                                width="stretch")
            c2.dataframe(ad[["Arsitektur", "seq_len", "units", "dropout", "lr", "pso_fitness_best", "n_params"]]
                         .rename(columns={"Arsitektur": "Pemodelan", "pso_fitness_best": "fitness"})
                         .assign(lr=lambda d: d.lr.map(lambda v: f"{v:.1e}")).round(4), hide_index=True, width="stretch")
            bf = ad.sort_values("pso_fitness_best", ascending=False).iloc[0]
            explain(f"Kiri: kenaikan global best tiap iterasi. Kanan: hyperparameter terbaik per pemodelan. Fitness PSO "
                    f"tertinggi dicapai {bf.Arsitektur} ({bf.pso_fitness_best:.4f}). Konfigurasi ini dipakai untuk melatih "
                    "ulang setiap pemodelan dengan 5 seed, lalu diuji di halaman berikutnya.")
    with t2:
        for tag, title in [("C", "Model C — PSO, 14 channel"), ("D", "Model D — PSO, channel hasil eliminasi")]:
            pr = runs(f"pso_{tag}_run_*.json")
            section(title)
            if not pr:
                need(f"pso_{tag}_run_0.json"); continue
            bb = max(pr, key=lambda r: r["best_fitness"]); b_ = bb["best_params"]
            kpis([("seq_len", b_["seq_len"], "panjang jendela", "#0f766e"), ("units", b_["units"], "neuron LSTM", "#6366f1"),
                  ("dropout", b_["dropout"], "laju dropout", "#0ea5e9"), ("learning rate", f"{b_['lr']:.1e}", "Adam", "#f59e0b")])
            H = pd.concat([pd.DataFrame(r["history"]).assign(seed=f"seed {r['seed']}") for r in pr])
            st.plotly_chart(px.line(H, x="iter", y="gbest", color="seed", markers=True, title="Global best per iterasi")
                            .update_layout(height=280, legend_title=None), width="stretch", key=f"pso_{tag}")
            explain(f"Fitness terbaik {bb['best_fitness']:.4f}: jendela {b_['seq_len']} langkah "
                    f"(≈{b_['seq_len'] / FS * 1000:.0f} ms), {b_['units']} unit, dropout {b_['dropout']}.")


# ================================================================= UJI MODEL
elif page == "Uji Model":
    hero("⑤ Uji Model", "Semua model diuji pada data test yang sama; kelas positif = mata tertutup.",
         ["Tahap 1: Model A–D", "Tahap 2: 4 pemodelan PSO", "5 seed"])
    explain("**Accuracy** = porsi prediksi benar. **Precision** = dari yang diprediksi tertutup, berapa yang benar tertutup. "
            "**Recall** = dari yang benar tertutup, berapa yang terdeteksi. **F1** = rata-rata harmonik precision dan "
            "recall; metrik utama karena data test hanya berisi ±8% mata tertutup. F1 validasi dipakai untuk memilih "
            "model, F1 test untuk melaporkan hasil akhir.", "Arti metrik")
    t1, t2 = st.tabs(["Tahap 1 · Model A–D", "Tahap 2 · 4 pemodelan PSO"])
    with t1:
        st.dataframe(pd.DataFrame([
            {"Model": "A Baseline LSTM", "Channel": "14", "Hyperparameter": "default", "Menguji": "pembanding"},
            {"Model": "B GA + LSTM", "Channel": "hasil eliminasi", "Hyperparameter": "default", "Menguji": "efek seleksi/eliminasi"},
            {"Model": "C PSO + LSTM", "Channel": "14", "Hyperparameter": "hasil PSO", "Menguji": "efek PSO"},
            {"Model": "D GA + PSO + LSTM", "Channel": "hasil eliminasi", "Hyperparameter": "hasil PSO", "Menguji": "gabungan"}]),
            hide_index=True, width="stretch")
        res = {k: J(v) for k, v in MODEL_FILES.items() if J(v)}
        if not res:
            need(*MODEL_FILES.values())
        else:
            rows = []
            for name, rr in res.items():
                s = metric_stats(rr)
                rows.append({"Model": name, "n seed": len(rr), **{k: m for k, (m, sd) in s.items()},
                             **{k + " std": sd for k, (m, sd) in s.items()},
                             "val F1": float(np.mean([x.get("val_f1", np.nan) for x in rr]))})
            tbl = pd.DataFrame(rows)
            best = tbl.sort_values("f1", ascending=False).iloc[0]
            bv = tbl.sort_values("val F1", ascending=False).iloc[0]
            fig = go.Figure()
            fig.add_bar(x=tbl.Model, y=tbl["val F1"], name="F1 validasi", marker_color="#0f766e",
                        text=[f"{v:.3f}" for v in tbl["val F1"]], textposition="outside")
            fig.add_bar(x=tbl.Model, y=tbl.f1, name="F1 test", marker_color="#f59e0b", error_y=dict(array=tbl["f1 std"]),
                        text=[f"{v:.3f}" for v in tbl.f1], textposition="outside")
            fig.update_layout(barmode="group", height=360, yaxis_range=[0, 1], legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig, width="stretch")
            st.dataframe(tbl[["Model", "accuracy", "precision", "recall", "f1", "f1 std", "val F1"]].round(4),
                         hide_index=True, width="stretch")
            explain(f"Di validasi, {bv.Model} tertinggi (F1 {bv['val F1']:.4f}). Di test, {best.Model} tertinggi "
                    f"(F1 {best.f1:.4f} ± {best['f1 std']:.4f}). Precision semua model hanya "
                    f"{tbl.precision.min():.2f}–{tbl.precision.max():.2f}: model terlalu sering menebak 'tertutup' karena "
                    "data test hanya berisi ±8% mata tertutup.")
            pick = st.selectbox("Detail model (seed 0)", list(res), index=len(res) - 1)
            r0 = res[pick][0]
            c3, c4 = st.columns(2)
            if "confusion_matrix" in r0:
                cm = np.array(r0["confusion_matrix"])
                c3.plotly_chart(px.imshow(cm, text_auto=True, x=["open", "closed"], y=["open", "closed"],
                                          labels=dict(x="prediksi", y="aktual"), color_continuous_scale="Teal",
                                          title="Confusion matrix").update_layout(height=300, coloraxis_showscale=False),
                                width="stretch")
            h = r0.get("history")
            if h:
                c4.plotly_chart(px.line(pd.DataFrame({"train": h["loss"], "val": h["val_loss"]}), title="Loss", markers=True)
                                .update_layout(height=300, xaxis_title="epoch", legend_title=None), width="stretch")
            if "confusion_matrix" in r0:
                (tn, fp), (fn, tp) = np.array(r0["confusion_matrix"])
                explain(f"{pick}: dari {tn + fp:,} sampel mata terbuka, {fp:,} salah diprediksi tertutup; dari {fn + tp} "
                        f"sampel mata tertutup, {tp} terdeteksi benar. Val loss yang naik sejak awal menandakan overfitting.")
    with t2:
        p = ART / "arch_comparison.csv"
        if not p.exists():
            st.info("Hasil belum ada. Jalankan **Bagian 10b** di notebook Colab, lalu unggah file `arch_*` ke `artifacts/`.")
        else:
            ad = pd.read_csv(p)
            bv = ad.sort_values("val_f1_m", ascending=False).iloc[0]
            bt = ad.sort_values("f1_m", ascending=False).iloc[0]
            kpis([("Terbaik di validasi", bv.Arsitektur, f"F1 val {bv.val_f1_m:.4f} → model final", "#0f766e"),
                  ("Terbaik di test", bt.Arsitektur, f"F1 test {bt.f1_m:.4f} ± {bt.f1_s:.4f}", "#6366f1")])
            fig = go.Figure()
            fig.add_bar(x=ad.Arsitektur, y=ad.val_f1_m, error_y=dict(array=ad.val_f1_s), name="F1 validasi",
                        marker_color="#0f766e", text=[f"{v:.3f}" for v in ad.val_f1_m], textposition="outside")
            fig.add_bar(x=ad.Arsitektur, y=ad.f1_m, error_y=dict(array=ad.f1_s), name="F1 test", marker_color="#f59e0b",
                        text=[f"{v:.3f}" for v in ad.f1_m], textposition="outside")
            fig.update_layout(barmode="group", height=360, yaxis_range=[0, 1], legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig, width="stretch")
            cols = ["Arsitektur", "accuracy_m", "precision_m", "recall_m", "f1_m", "f1_s", "val_f1_m", "n_params"]
            st.dataframe(ad[cols].rename(columns={"Arsitektur": "Pemodelan", "accuracy_m": "accuracy",
                                                  "precision_m": "precision", "recall_m": "recall", "f1_m": "F1 test",
                                                  "f1_s": "std F1", "val_f1_m": "F1 validasi", "n_params": "parameter"})
                         .round(4), hide_index=True, width="stretch")
            explain(arch_analysis(ad), "Analisis perbandingan 4 pemodelan")


# ================================================================= FUZZY
elif page == "Keputusan Fuzzy":
    hero("⑥ Keputusan Fuzzy Mamdani", "Tahap akhir: keluaran LSTM diubah menjadi status Awake, Transition, atau "
         "Drowsiness Indication.", ["AND = min", "implikasi = min", "agregasi = max", "defuzzifikasi = centroid"])
    explain("Model machine learning hanya menjawab 'mata terbuka atau tertutup'. Fuzzy diletakkan paling akhir karena "
            "berfungsi sebagai **pengambil keputusan**: ia tidak mengubah prediksi LSTM, tetapi menafsirkannya bersama "
            "riwayat 1 detik agar kedipan singkat tidak langsung dianggap kantuk.", "Posisi fuzzy dalam sistem")
    section("Dasar klasifikasi", "dua input dari machine learning")
    kpis([("Input 1 · p_closed", "0 – 1", "probabilitas mata tertutup dari LSTM pada langkah ini", "#6366f1"),
          ("Input 2 · closed_ratio", "0 – 1", "porsi prediksi 'tertutup' dalam 128 sampel (±1 detik) terakhir", "#0ea5e9"),
          ("Output · skor", "0 – 100", "makin tinggi makin kuat indikasi mata tertutup", "#0f172a")])
    st.dataframe(pd.DataFrame([
        {"Himpunan input": "Low", "Bentuk": "trapesium (0; 0; 0,3; 0,5)", "Arti": "jarang/kecil kemungkinan tertutup"},
        {"Himpunan input": "Medium", "Bentuk": "segitiga (0,3; 0,5; 0,7)", "Arti": "ragu-ragu, sekitar setengah"},
        {"Himpunan input": "High", "Bentuk": "trapesium (0,5; 0,7; 1; 1)", "Arti": "sering/kuat kemungkinan tertutup"}]),
        hide_index=True, width="stretch")
    state_cards()
    c1, c2 = st.columns([1, 1])
    c1.plotly_chart(rule_matrix(), width="stretch")
    with c2:
        explain("Baca matriks: kolom = p_closed, baris = closed_ratio.\n"
                "• **Awake** bila keduanya rendah, atau p_closed sedang tetapi riwayatnya rendah (kemungkinan kedipan).\n"
                "• **Transition** bila keduanya sedang, atau keduanya bertentangan (Low–High / High–Low): sistem belum "
                "yakin, misalnya mata baru mulai terpejam atau baru terbuka.\n"
                "• **Drowsiness Indication** bila p_closed tinggi dan riwayatnya sedang–tinggi, atau p_closed sedang "
                "dengan riwayat tinggi: mata tertutup bertahan, bukan kedipan.", "Cara membaca aturan")

    section("Simulator", "geser input untuk melihat proses inferensi")
    c = st.columns(2)
    p = c[0].slider("p_closed (probabilitas LSTM)", 0.0, 1.0, 0.62, 0.01)
    r = c[1].slider("closed_ratio (±1 detik terakhir)", 0.0, 1.0, 0.37, 0.01)
    score, label, det = fuzzy_infer(p, r, return_details=True)
    a, b = st.columns([1, 1.4])
    with a:
        status_card(label[0], score[0])
    b.plotly_chart(gauge(score[0], 250), width="stretch")
    lv = ["Low", "Medium", "High"]
    mp = {k: float(IN_MF[k](p)) for k in lv}
    mr = {k: float(IN_MF[k](r)) for k in lv}
    act = [(a_, b_, o, float(w)) for (a_, b_, o), w in zip(RULES, det["rule_strength"][0]) if w > 0]
    explain("Fuzzifikasi: p_closed " + ", ".join(f"{k} {v:.2f}" for k, v in mp.items() if v > 0)
            + " · closed_ratio " + ", ".join(f"{k} {v:.2f}" for k, v in mr.items() if v > 0) + ".\n"
            + "Aturan aktif: " + "; ".join(f"{a_}–{b_} → {o} ({w:.2f})" for a_, b_, o, w in act) + ".\n"
            + f"Hasil agregasi didefuzzifikasi dengan centroid menjadi skor **{score[0]:.1f}**, sehingga status "
              f"**{label[0]}** (Awake < 35 ≤ Transition < 65 ≤ Drowsiness).", "Perhitungan saat ini")

    c1, c2 = st.columns(2)
    xx = np.linspace(0, 1, 201)
    fig = go.Figure()
    for (name, f), col in zip(IN_MF.items(), ["#10b981", "#f59e0b", "#ef4444"]):
        fig.add_scatter(x=xx, y=f(xx), name=name, line=dict(color=col, width=2.5))
    fig.add_vline(x=p, line_dash="dash", line_color="#0f172a", annotation_text="p_closed", annotation_position="top left")
    fig.add_vline(x=r, line_dash="dot", line_color="#6366f1", annotation_text="closed_ratio", annotation_position="bottom right")
    fig.update_layout(title="Fungsi keanggotaan input", height=320, legend=dict(orientation="h", y=-0.2))
    c1.plotly_chart(fig, width="stretch")
    fig = go.Figure()
    for name, mf in OUT_MF.items():
        fig.add_scatter(x=U, y=mf, name=name, line=dict(color=STATE_COLOR[name], width=1.5))
    fig.add_scatter(x=U, y=det["aggregated"][0], fill="tozeroy", name="Agregasi",
                    line=dict(color="#0f172a", width=2), fillcolor="rgba(15,23,42,.18)")
    fig.add_vline(x=score[0], line_dash="dash", annotation_text=f"centroid {score[0]:.1f}")
    fig.update_layout(title="Output & agregasi", height=320, legend=dict(orientation="h", y=-0.2))
    c2.plotly_chart(fig, width="stretch")

    section("Basis aturan", "9 aturan, kekuatan = min(μ input)")
    st.dataframe(pd.DataFrame([{"IF p_closed": a_, "AND closed_ratio": b_, "THEN": o, "Kekuatan": float(w)}
                               for (a_, b_, o), w in zip(RULES, det["rule_strength"][0])]),
                 column_config={"Kekuatan": st.column_config.ProgressColumn("Kekuatan", min_value=0, max_value=1, format="%.3f")},
                 hide_index=True, width="stretch")

    resF = J("arch_fuzzy.json") or J("model_E_fuzzy.json")
    if resF:
        src_name = ARCH_INFO.get(resF.get("arch"), ("Model D",))[0] if resF.get("arch") else "Model D"
        section("Keputusan fuzzy pada data test", f"keluaran {src_name}")
        d = pd.DataFrame({"Status": OUT_NAMES,
                          "Jumlah": [resF["state_distribution"].get(s, 0) for s in OUT_NAMES],
                          "Rasio closed asli": [resF["true_closed_ratio_per_state"].get(s) for s in OUT_NAMES]})
        fig = go.Figure(go.Bar(x=d.Jumlah, y=d.Status, orientation="h", marker_color=[STATE_COLOR[s] for s in d.Status],
                               text=[f"{j:,} langkah · tertutup asli {r_:.1%}" if r_ is not None else f"{j:,}"
                                     for j, r_ in zip(d.Jumlah, d["Rasio closed asli"])], textposition="auto"))
        fig.update_layout(height=230, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
        tot = d.Jumlah.sum()
        rd = d.set_index("Status")["Rasio closed asli"]
        explain(f"Dari {tot:,} langkah waktu test, fuzzy memutuskan "
                + ", ".join(f"{s} {j:,} ({j / tot:.0%})" for s, j in zip(d.Status, d.Jumlah))
                + f". Kolom 'tertutup asli' adalah proporsi label sebenarnya mata tertutup pada langkah dengan status tersebut. "
                  f"Idealnya Drowsiness paling tinggi; di sini Drowsiness {rd['Drowsiness Indication']:.1%} karena LSTM "
                  "terlalu sering memprediksi tertutup pada data test. Logika fuzzy benar, tetapi ketepatannya mengikuti "
                  "kualitas prediksi LSTM.")


# ================================================================= MONITORING
elif page == "Monitoring":
    hero("⑦ Monitoring Eye-State", "Seluruh alur berjalan: LSTM memprediksi peluang mata tertutup, fuzzy mengambil keputusan.",
         ["Playback rekaman", FINAL_NAME])
    if not need(FINAL_FILE, "preprocessor.json"):
        st.stop()
    prep = J("preprocessor.json")
    opts = {FINAL_NAME: (FINAL_FILE, FINAL_CFG)}
    if FINAL_FILE != "final_model.keras" and (ART / "final_model.keras").exists() and cfg:
        opts["Model D: GA + PSO + LSTM"] = ("final_model.keras", cfg)
    c0, c1 = st.columns([1.4, 1])
    mname = c0.selectbox("Model machine learning", list(opts))
    mfile, mcfg = opts[mname]
    src = c1.segmented_control("Sumber data", ["Split test dataset", "Seluruh dataset", "Upload CSV"],
                               default="Split test dataset") or "Split test dataset"
    df = None
    if src == "Upload CSV":
        st.caption("CSV berisi 14 kolom channel: " + ", ".join(FEATURES) + f" (kolom `{TARGET}` opsional).")
        up = st.file_uploader("Pilih file CSV", type="csv")
        if up:
            df = pd.read_csv(up)
            if df.shape[1] in (14, 15) and not set(FEATURES).issubset(df.columns):
                df.columns = (FEATURES + [TARGET])[:df.shape[1]]
            if not set(FEATURES).issubset(df.columns):
                st.error("Kolom channel tidak lengkap."); st.stop()
    else:
        full = dataset()
        if full is None:
            need("eeg_eye_state.csv"); st.stop()
        df = split_segments(full, **SPLIT)["test"] if src == "Split test dataset" else [full]
    if df is None:
        st.stop()

    window = st.sidebar.slider("Jendela closed_ratio (sampel)", 32, 512, 128, 32,
                               help="128 sampel ≈ 1 detik (128 Hz), sama seperti notebook.")

    @st.cache_data(show_spinner="Menjalankan LSTM…")
    def run(df_, w, mfile_, mcfg_):
        out = predict(load_keras(mfile_), df_, prep, mcfg_)
        out["closed_ratio"] = rolling_ratio(out["pred"].values, w)
        out["score"], out["status"] = fuzzy_infer(out["p_closed"].values, out["closed_ratio"].values)
        return out

    out = run(df, window, mfile, mcfg)
    out["t_sec"] = np.arange(len(out)) / FS
    explain("Langkah per waktu: (1) 14 channel dipotong dan distandardisasi, (2) channel hasil GA diambil dan dibentuk "
            f"jendela {mcfg['seq_len']} langkah, (3) LSTM menghasilkan p_closed, (4) closed_ratio dihitung dari prediksi "
            f"{window} sampel terakhir, (5) fuzzy memberi skor dan status.", "Apa yang terjadi di halaman ini")

    cpos, cplay = st.columns([5, 1])
    pos = cpos.slider("Posisi waktu (detik)", 0.0, float(out["t_sec"].iloc[-1]), float(out["t_sec"].iloc[-1]), 1 / FS)
    cplay.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    play = cplay.button("▶ Putar", width="stretch")
    live = st.empty()

    def render(i):
        r = out.iloc[i]
        with live.container():
            a, b, c = st.columns([1.1, 1.3, 2.1])
            with a:
                status_card(r.status, r.score)
                kpis([("p_closed", f"{r.p_closed:.3f}", "peluang mata tertutup", "#6366f1"),
                      ("closed_ratio", f"{r.closed_ratio:.3f}", f"rasio {window} sampel terakhir", "#0ea5e9")])
            b.plotly_chart(gauge(r.score, 270), width="stretch", key=f"g_{i}")
            lo = max(0, i - 10 * FS)
            seg = out.iloc[lo:i + 1]
            fig = go.Figure()
            for s, (y0, y1) in {"Awake": (0, 35), "Transition": (35, 65), "Drowsiness Indication": (65, 100)}.items():
                fig.add_hrect(y0=y0, y1=y1, fillcolor=STATE_COLOR[s], opacity=0.08, line_width=0)
            fig.add_scatter(x=seg.t_sec, y=seg.score, name="Skor fuzzy", line=dict(color="#0f172a", width=2.5))
            fig.add_scatter(x=seg.t_sec, y=seg.p_closed * 100, name="p_closed ×100", line=dict(color="#6366f1", width=1))
            if "y" in seg:
                fig.add_scatter(x=seg.t_sec, y=seg.y * 100, name="Label asli", line=dict(color="#94a3b8", dash="dot", width=1))
            fig.update_layout(height=300, yaxis_range=[0, 100], xaxis_title="detik", title="10 detik terakhir",
                              legend=dict(orientation="h", y=-0.3))
            c.plotly_chart(fig, width="stretch", key=f"live_{i}")

    i0 = min(int(np.searchsorted(out["t_sec"].values, pos)), len(out) - 1)
    if play:
        for i in range(i0, len(out), FS // 4):
            render(i); time.sleep(0.15)
    else:
        render(i0)
    explain(f"Status saat ini {STATE_INFO[out.iloc[i0].status]['arti'].split('.')[0].lower()}. Grafik kanan: garis hitam = "
            "skor fuzzy, garis ungu = p_closed × 100, garis titik abu = label asli (100 = tertutup). Pita warna latar "
            "menunjukkan wilayah status (hijau Awake, kuning Transition, merah Drowsiness).")

    section("Ringkasan seluruh rekaman")
    c1, c2 = st.columns([2.2, 1])
    fig = go.Figure()
    for s in OUT_NAMES:
        d = out[out.status == s]
        fig.add_scatter(x=d.t_sec, y=d.score, mode="markers", name=s, marker=dict(size=4, color=STATE_COLOR[s]))
    fig.update_layout(height=320, xaxis_title="detik", yaxis_title="skor fuzzy", legend=dict(orientation="h", y=-0.25))
    c1.plotly_chart(fig, width="stretch")
    dist = out["status"].value_counts().reindex(OUT_NAMES, fill_value=0)
    fig = go.Figure(go.Pie(labels=dist.index, values=dist.values, hole=.62,
                           marker=dict(colors=[STATE_COLOR[s] for s in dist.index])))
    fig.update_layout(height=320, showlegend=True, legend=dict(orientation="h", y=-0.1),
                      annotations=[dict(text=f"{len(out):,}<br>langkah", showarrow=False, font=dict(size=14))])
    c2.plotly_chart(fig, width="stretch")
    if "y" in out:
        from sklearn.metrics import accuracy_score, f1_score
        kpis([("Akurasi LSTM", f"{accuracy_score(out.y, out.pred):.3f}", "terhadap label asli", "#0f766e"),
              ("F1 kelas tertutup", f"{f1_score(out.y, out.pred, zero_division=0):.3f}", "terhadap label asli", "#6366f1"),
              ("Mata tertutup (asli)", f"{out.y.mean():.1%}", "dari seluruh langkah", "#f59e0b")])
        tb = out.groupby("status")["y"].agg(["count", "mean"]).rename(
            columns={"count": "jumlah", "mean": "rasio closed asli"}).reindex(OUT_NAMES)
        st.dataframe(tb, width="stretch")
        explain(f"Model ini mencapai akurasi {accuracy_score(out.y, out.pred):.3f} dan F1 "
                f"{f1_score(out.y, out.pred, zero_division=0):.3f} pada data yang dipilih. Tabel menunjukkan berapa langkah "
                "masuk ke setiap status dan berapa persen di antaranya benar-benar mata tertutup.")
    st.download_button("⬇ Unduh hasil (CSV)", out.to_csv(index=False), "hasil_monitoring.csv", "text/csv")

st.markdown("<div class='foot'>EEG Eye-State Intelligent Monitoring · Kelompok 14 · "
            "GA + PSO + LSTM → keputusan Fuzzy Mamdani</div>", unsafe_allow_html=True)
