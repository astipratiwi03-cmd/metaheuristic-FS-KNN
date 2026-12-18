"""
META·FS — Feature Selection Lab
Dashboard interaktif untuk hasil eksperimen seleksi fitur metaheuristik (GA · SA · Hybrid GA–SA) dengan evaluator KNN.

Jalankan lokal :  streamlit run app.py
Deploy online  :  push app.py + requirements.txt + .streamlit/ + results/ (+ datasets/ + assets/) ke GitHub,
                  lalu hubungkan repo itu di Streamlit Community Cloud (share.streamlit.io).
"""
from __future__ import annotations

import base64
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Identitas proyek (boleh diisi; kalau kosong, baris kredit tidak ditampilkan)
# ─────────────────────────────────────────────────────────────────────────────
AUTHOR_NAME = ""          # contoh: "Asti Pratiwi"
COURSE_NAME = ""          # contoh: "Metaheuristik · Semester Ganjil 2026"
PROJECT_TITLE = "Seleksi Fitur dengan GA, SA & Hybrid GA–SA untuk Klasifikasi KNN"


def _page_icon():
    try:
        from PIL import Image, ImageDraw
        im = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((4, 4, 92, 92), radius=24, fill="#030712")
        for i, (x, y) in enumerate([(26, 30), (48, 30), (70, 30), (26, 52), (48, 52), (70, 52), (26, 74), (48, 74), (70, 74)]):
            on = i in (0, 4, 5, 7)
            d.ellipse((x - 7, y - 7, x + 7, y + 7), fill="#E5D6FF" if on else "#171717")
        return im
    except Exception:
        return None


st.set_page_config(
    page_title="META·FS · Feature Selection Lab",
    page_icon=_page_icon(),
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": f"**META·FS** — {PROJECT_TITLE}"},
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA_DIRS = [ROOT / "datasets", ROOT]
SUMMARY = RESULTS / "experiment_summary.csv"


@st.cache_resource
def _sig_holder() -> dict:
    return {}


def _results_signature() -> tuple:
    out = []
    for f in (SUMMARY, RESULTS / "dashboard_manifest.csv", RESULTS / "baseline_metrics.csv"):
        try:
            stt = f.stat()
            out.append((f.name, stt.st_mtime_ns, stt.st_size))
        except OSError:
            out.append((f.name, 0, 0))
    return tuple(out)


# Hasil eksperimen berubah (notebook dijalankan ulang) -> buang cache lama otomatis,
# jadi dashboard tidak perlu direstart supaya angkanya sinkron.
_sig = _results_signature()
_holder = _sig_holder()
if _holder.get("sig") != _sig:
    st.cache_data.clear()
    _holder["sig"] = _sig

# Konstanta eksperimen (sama dengan protokol di notebook)
ALPHA, BETA = 0.8, 0.2
TF = 0.01
DELTA_SCALE = 10000.0
MICC_KEEP = {"WDBC": 20, "SPECTF": 30, "Leukemia": 500}

# ─────────────────────────────────────────────────────────────────────────────
# Palet: kontras tinggi (teks gelap di latar terang), warna aksen dipakai hemat
# ─────────────────────────────────────────────────────────────────────────────
INK, BODY, STEEL, MUTE, LINE = "#030712", "#030712", "#6B7280", "#9CA3AF", "#E5E7EB"
BG, WHITE = "#F4EEFF", "#FFFFFF"
LIME, LIME_S, LIME_D = "#E5D6FF", "#F1EAFF", "#4B2FA0"
PRIMARY, PRIMARY_D, PRIMARY_S = "#030712", "#171717", "#F1EAFF"
TURQ, BLUE, PINK, LAV = "#8E6BE0", "#030712", "#2A8FA8", "#8E6BE0"      # nama lama dipertahankan
AMBER = "#9A6B00"
AMBER_MK = "#F5B800"   # warna penanda bintang/diamond di grafik (terang); AMBER di atas khusus teks
OK_C, BAD_C, WARN_C = "#2F6B12", "#B45309", "#B45309"

ALG_KEYS = ["GA", "SA", "Hybrid_GA_SA"]
ALG_NAME = {"GA": "Genetic Algorithm", "SA": "Simulated Annealing", "Hybrid_GA_SA": "Hybrid GA–SA"}
ALG_SHORT = {"GA": "GA", "SA": "SA", "Hybrid_GA_SA": "Hybrid GA–SA"}
ALG_COLOR = {"GA": "#030712", "SA": "#2A8FA8", "Hybrid_GA_SA": "#8E6BE0"}
ALG_TEXT = {"GA": "#171717", "SA": "#1F6F85", "Hybrid_GA_SA": "#5B3FB0"}      # versi gelap untuk teks
ALG_SOFT = {"GA": "#EEEEF0", "SA": "#E4F6FA", "Hybrid_GA_SA": "#F1EAFF"}
ALG_TAGLINE = {
    "GA": "Banyak kandidat berevolusi bersama",
    "SA": "Satu kandidat diperbaiki pelan-pelan",
    "Hybrid_GA_SA": "SA dulu, lalu evolusi",
}
SCEN_NAME = {"direct": "All features (Direct)", "MICC_CLUSTER": "MICC + Clustering"}
SCEN_BTN = {"MICC_CLUSTER": "MICC filtered", "direct": "All features"}
DATASET_ORDER = ["WDBC", "SPECTF", "Leukemia"]
DS_EMOJI_FREE_TAG = {"WDBC": "Kanker payudara", "SPECTF": "Jantung", "Leukemia": "Ekspresi gen"}
CLASS_COLORS = ["#2A8FA8", "#8E6BE0", "#030712", "#6B7280", "#4E9F17"]
CRIT, ASC = "fitness_validation", True

METRIC_LABEL = {
    "fitness_validation": "Fitness validasi",
    "accuracy": "Akurasi test",
    "precision_macro": "Precision (macro)",
    "recall_macro": "Recall (macro)",
    "f1_macro": "F1-macro test",
    "roc_auc": "ROC-AUC test",
    "n_selected": "Fitur terpilih",
    "feature_reduction_pct": "Reduksi fitur (%)",
    "runtime_seconds": "Waktu (detik)",
}


def _ic(path: str, size: int = 20, sw: float = 2.0) -> str:
    return (f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="currentColor" '
            f'stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{path}</svg>')


# Ikon garis sederhana (tanpa emoji supaya rapi di semua perangkat)
SVG = {
    "target": _ic('<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5" fill="currentColor"/>'),
    "chart": _ic('<path d="M3 17l6-6 4 4 7-7"/><path d="M14 8h6v6"/>'),
    "layers": _ic('<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 12 12 17 22 12"/><polyline points="2 17 12 22 22 17"/>'),
    "clock": _ic('<circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/>'),
    "cpu": _ic('<rect x="4" y="4" width="16" height="16" rx="3"/><rect x="9" y="9" width="6" height="6" rx="1"/>'),
    "check": _ic('<polyline points="20 6 9 17 4 12"/>', sw=2.4),
    "filter": _ic('<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>'),
    "award": _ic('<circle cx="12" cy="8" r="6"/><path d="M15.477 12.89L17 22l-5-3-5 3 1.523-9.11"/>'),
    "zap": _ic('<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>'),
    "compass": _ic('<circle cx="12" cy="12" r="9"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/>'),
    "database": _ic('<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>'),
    "book": _ic('<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>'),
    "dna": _ic('<path d="M7 3c0 6 10 6 10 12s-10 6-10 6"/><path d="M17 3c0 6-10 6-10 12s10 6 10 6"/><path d="M8 7h8M8 17h8"/>'),
    "heart": _ic('<path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 0 0-7.8 7.8l1 1.1L12 21l7.8-7.5 1-1.1a5.5 5.5 0 0 0 0-7.8z"/>'),
    "microscope": _ic('<path d="M6 18h8"/><path d="M3 22h18"/><path d="M14 22a7 7 0 1 0 0-14h-1"/><path d="M9 14h2"/><path d="M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2z"/><path d="M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3"/>'),
    "sliders": _ic('<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>'),
    "bulb": _ic('<path d="M9 18h6"/><path d="M10 22h4"/><path d="M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.3 1 2.1V17h6v-.2c0-.8.4-1.6 1-2.1A7 7 0 0 0 12 2z"/>'),
    "alert": _ic('<path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>'),
    "info": _ic('<circle cx="12" cy="12" r="9"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>'),
    "lock": _ic('<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>', size=14),
}

# ─────────────────────────────────────────────────────────────────────────────
# Grid parameter eksperimen (identik dengan notebook)
# ─────────────────────────────────────────────────────────────────────────────

# Parameter grid
_GA = [
    (20, 30, .7, .01), (20, 30, .9, .05), (20, 50, .7, .05), (20, 50, .9, .01),
    (30, 30, .7, .05), (30, 30, .9, .01), (30, 50, .7, .01), (30, 50, .9, .05),
    (20, 30, .7, .05), (20, 30, .9, .01), (20, 50, .7, .01), (20, 50, .9, .05),
    (30, 30, .7, .01), (30, 30, .9, .05), (30, 50, .7, .05), (30, 50, .9, .01),
]
_SA = [
    (100, .90, 100), (100, .95, 300), (100, .99, 100), (100, .99, 300),
    (500, .90, 300), (500, .95, 100), (500, .95, 300), (500, .99, 300),
    (100, .90, 300), (100, .95, 100), (500, .90, 100), (500, .99, 100),
]
_HGA = [
    (20, 30, .7, .01, 100, .90, 50), (20, 30, .9, .05, 500, .95, 100),
    (20, 50, .7, .05, 100, .99, 50), (20, 50, .9, .01, 500, .99, 100),
    (30, 30, .7, .05, 500, .90, 100), (30, 30, .9, .01, 100, .95, 50),
    (30, 50, .7, .01, 500, .95, 100), (30, 50, .9, .05, 100, .99, 100),
]


# Grid Hybrid: v6 = grid GA yang sama (16 dasar x fixed/adaptive = 32) + SA tetap; legacy = 8 dasar parsial.
# Dideteksi dari hasil: kalau ada config HGA-09 atau lebih, berarti notebook sudah dijalankan dengan grid v6.
_HGA_SA_FIXED = (100, .95, 100)


def _detect_hybrid_v6() -> bool:
    try:
        ids = pd.read_csv(SUMMARY, usecols=["algorithm", "config_id"])
        ids = ids[ids["algorithm"] == "Hybrid_GA_SA"]["config_id"].str.extract(r"HGA-(\d+)")[0].dropna().astype(int)
        return True if ids.empty else bool(ids.max() > 8)
    except Exception:
        return True


HYBRID_V6 = _detect_hybrid_v6()


def _build_params() -> pd.DataFrame:
    rows = []
    for i, (pop, gens, pc, pm) in enumerate(_GA, 1):
        for mode in ["fixed", "adaptive"]:
            rows.append(dict(algorithm="GA", config_id=f"GA-{i:02d}-{mode.upper()}", base_id=f"GA-{i:02d}",
                             p_pop=pop, p_gens=gens, p_pc=pc, p_pm=pm, p_mode=mode))
    for i, (T0, c, it) in enumerate(_SA, 1):
        rows.append(dict(algorithm="SA", config_id=f"SA-{i:02d}-TF", base_id=f"SA-{i:02d}",
                         p_T0=T0, p_cooling=c, p_iters=it, p_Tf=TF))
    hga = ([(pop, gens, pc, pm) + _HGA_SA_FIXED for (pop, gens, pc, pm) in _GA] if HYBRID_V6 else _HGA)
    for i, (pop, gens, pc, pm, T0, c, it) in enumerate(hga, 1):
        for mode in ["fixed", "adaptive"]:
            rows.append(dict(algorithm="Hybrid_GA_SA", config_id=f"HGA-{i:02d}-{mode.upper()}", base_id=f"HGA-{i:02d}",
                             p_pop=pop, p_gens=gens, p_pc=pc, p_pm=pm, p_mode=mode,
                             p_T0=T0, p_cooling=c, p_iters=it, p_Tf=TF))
    return pd.DataFrame(rows)


PARAMS = _build_params()

# ═════════════════════════════════════════════════════════════════════════════
# 2. VERIFIED DATASET METADATA
# ═════════════════════════════════════════════════════════════════════════════
_WD = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave points", "symmetry", "fractal dimension",
]
_WD_DESC = [
    "Mean distance from center to perimeter",
    "Standard deviation of gray-scale values",
    "Nuclear contour perimeter",
    "Nuclear cross-sectional area",
    "Local variation in radius lengths",
    "Perimeter² / area − 1.0",
    "Severity of concave contour portions",
    "Number of concave contour portions",
    "Nuclear symmetry",
    "Coastline approximation − 1",
]

DATASET_INFO = {
    "WDBC": dict(
        title="Breast Cancer Wisconsin (Diagnostic)",
        short_tag="Citra medis · biopsi FNA",
        image="dataset_wdbc.jpg",
        img_caption="Ilustrasi sitologi biopsi FNA: inti sel tumor jinak (kiri, bulat halus) vs sel ganas (kanan, kontur cekung & tidak beraturan beserta garis ukur morfometri).",
        task="Klasifikasi biner: tumor Benign (jinak) vs Malignant (ganas).",
        files="wdbc.data (569 × 32)",
        samples=569, features=30, n_classes=2, missing="0",
        class_summary="Benign (0): 357 (62.7%) · Malignant (1): 212 (37.3%)",
        source_label="UCI ML Repository #17 · Street et al. (SPIE, 1993)",
        sources=[
            ("UCI Repository #17", "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic"),
            ("Street et al. (SPIE 1993)", "https://www.spiedigitallibrary.org/conference-proceedings-of-spie/1905/1/Nuclear-feature-extraction-for-breast-tumor-diagnosis/10.1117/12.148698.full"),
        ],
        background=(
            "Kanker payudara adalah salah satu kanker paling umum di dunia. Untuk memeriksa benjolan payudara secara minimal invasif, "
            "dokter mengambil sampel cairan sel menggunakan jarum halus (Fine Needle Aspirate / FNA), lalu memotretnya di bawah mikroskop digital."
        ),
        goal=(
            "Membedakan tumor <b>Benign (jinak)</b> vs <b>Malignant (ganas)</b> secara objektif & akurat agar pasien tumor jinak terhindar dari operasi biopsi bedah yang tidak perlu, "
            "sementara kasus ganas segera ditangani lebih dini."
        ),
        extraction=(
            "Dari setiap citra mikroskop, algoritma kontur aktif ('snakes') mengukur <b>10 ciri bentuk inti sel</b> (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) "
            "dalam 3 statistik (<b>mean, SE, worst</b>) → total <b>30 fitur numerik</b>. Karena fitur ukuran saling tumpang tindih, seleksi fitur membantu KNN membuang fitur redundan."
        ),
        desc="30 continuous nuclear morphometry features extracted from digitized FNA breast mass images (10 metrics × mean, SE, worst).",
        why_fs="High collinearity among size metrics (radius, perimeter, area) makes feature selection ideal for compact, fast KNN.",
        classes={"B": "Benign", "M": "Malignant", "0": "Benign (B)", "1": "Malignant (M)"},
        class_code_map={0: "Benign", 1: "Malignant"},
        alias={f"feature_{i + 1}": f"{_WD[i % 10]} ({['mean', 'SE', 'worst'][i // 10]})" for i in range(30)},
        note_extra="Complete dataset with 0 missing values. Encoded as B → 0, M → 1.",
    ),
    "SPECTF": dict(
        title="SPECTF Heart Tomography",
        short_tag="Kardiologi nuklir · 22 ROI",
        image="dataset_spectf.jpg",
        img_caption="Ilustrasi tomografi kardiologi nuklir SPECT: pemindaian perfusi aliran darah otot jantung pada 22 Region of Interest (ROI) dalam kondisi Rest vs Stress.",
        task="Klasifikasi biner: jantung Normal (0) vs Abnormal (1).",
        files="SPECTF.train (80) + SPECTF.test (187) → 267 × 45",
        samples=267, features=44, n_classes=2, missing="0",
        class_summary="Normal (0): 55 (20.6%) · Abnormal (1): 212 (79.4%)",
        source_label="UCI ML Repository #96 · Kurgan et al. (2001)",
        sources=[("UCI Repository #96", "https://archive.ics.uci.edu/dataset/96/spectf+heart")],
        background=(
            "Penyakit jantung koroner sering dinilai menggunakan pemindaian <b>SPECT (Single Photon Emission Computed Tomography)</b> — "
            "teknik pencitraan nuklir 3D yang memetakan aliran darah (perfusi) pada otot jantung pasien saat beristirahat (Rest) dan saat diberi beban (Stress)."
        ),
        goal=(
            "Mengklasifikasikan kondisi jantung pasien ke kelas <b>Normal (0)</b> vs <b>Abnormal (1)</b> secara otomatis untuk membantu dokter kardiologi "
            "mendeteksi penyumbatan atau penurunan perfusi jantung dari citra tomografi yang kompleks."
        ),
        extraction=(
            "Citra 3D jantung diringkas menjadi <b>22 Region of Interest (ROI)</b>, masing-masing diukur intensitas pikselnya (skala 0–100) saat <b>Rest (F1R–F22R)</b> dan <b>Stress (F1S–F22S)</b> → total <b>44 fitur</b>. "
            "Ketidakseimbangan kelas (1 : 3,85) & korelasi antar-ROI membuat seleksi fitur penting agar KNN fokus pada segmen jantung paling kritis."
        ),
        desc="44 continuous pixel-count features (0–100) summarizing 22 cardiac Regions of Interest (ROI) during Rest (F1R–F22R) and Stress (F1S–F22S).",
        why_fs="Class imbalance (1 : 3.85) and correlated ROIs require careful subset selection to improve KNN decision boundaries.",
        classes={"0": "Normal", "1": "Abnormal"},
        class_code_map={0: "Normal", 1: "Abnormal"},
        alias={f"feature_{j}": f"ROI {(j + 1) // 2} ({'Rest' if j % 2 else 'Stress'})" for j in range(1, 45)},
        note_extra="Uses corrected SPECTF.test per DonorNote.txt, merged (267 samples) for consistent stratified cross-validation.",
    ),
    "Leukemia": dict(
        title="Leukemia Microarray (Leukaemiamattest)",
        short_tag="Genomik berdimensi tinggi · fitur ≫ sampel",
        image="dataset_leukemia.jpg",
        img_caption="Ilustrasi DNA Microarray: ribuan probe ekspresi gen diukur serentak pada satu chip kaca untuk menemukan biomarker pembeda leukemia akut ALL vs AML.",
        task="Klasifikasi biner: leukemia akut ALL (a) vs AML (b).",
        files="leukaemiamattest.csv (72 × 5,148)",
        samples=72, features=5147, n_classes=2, missing="0",
        class_summary="ALL (a / 0): 47 (65.3%) · AML (b / 1): 25 (34.7%)",
        source_label="SAGA GitHub (Marjit et al., 2023) · Golub et al. (1999)",
        sources=[
            ("SAGA GitHub (Marjit et al., 2023)", "https://github.com/shyammarjit/SAGA"),
            ("OpenIntro Golub (7,129-probe variant)", "https://www.openintro.org/data/index.php?data=golub"),
        ],
        background=(
            "Leukemia akut terbagi menjadi dua subtipe utama: <b>ALL (Acute Lymphoblastic Leukemia)</b> dan <b>AML (Acute Myeloid Leukemia)</b>. "
            "Secara visual di mikroskop biasa keduanya sulit dibedakan, namun keduanya memerlukan <b>protokol kemoterapi yang sangat berbeda</b> agar pengobatan berhasil."
        ),
        goal=(
            "Mengklasifikasikan pasien secara presisi ke subtipe <b>ALL (a)</b> vs <b>AML (b)</b> berbasis profil ekspresi gen molekuler, "
            "sekaligus menemukan <b>subset kecil gen biomarker</b> yang paling menentukan diagnosis."
        ),
        extraction=(
            "RNA dari sampel sumsum tulang/darah diukur lewat chip <b>DNA Microarray</b> menghasilkan <b>5.147 fitur ekspresi gen</b> (Attr_1–Attr_5147) untuk hanya <b>72 pasien</b> (rasio F/S = 71,49). "
            "Di ruang super-tinggi ini, KNN lumpuh tanpa pemangkasan MICC (→ 500 gen) dan seleksi metaheuristik GA/SA/Hybrid."
        ),
        desc="5,147 gene expression attributes (Attr_1–Attr_5147) across 72 patient samples from the SAGA benchmark repository (Marjit et al., 2023, Table 1).",
        why_fs="Extreme feature-to-sample ratio (5,147 / 72 = 71.49). MICC pre-filtering (→ 500 genes) + metaheuristics prevents curse of dimensionality in KNN.",
        classes={"a": "ALL", "b": "AML", "0": "ALL (a)", "1": "AML (b)"},
        class_code_map={0: "ALL", 1: "AML"},
        alias={},
        note_extra="Provenance note: This project uses leukaemiamattest.csv from SAGA GitHub (5,147 genes, 2 classes a/b). OpenIntro's golub link is a distinct R variant (7,129 probes, 6 metadata cols, 3 classes: allB, allT, aml).",
    ),
}



# ─────────────────────────────────────────────────────────────────────────────
# Panduan arti fitur (untuk halaman Dataset dan daftar fitur terpilih)
# ─────────────────────────────────────────────────────────────────────────────
WD_MEASURES = [
    ("radius", "Radius", "Jari-jari inti sel: rata-rata jarak dari titik pusat ke tepi inti.", "Seperti mengukur jari-jari sebuah koin."),
    ("texture", "Texture", "Seberapa bervariasi tingkat keabuan (gray-scale) di dalam inti sel.", "Makin berbintik atau tidak merata, makin tinggi."),
    ("perimeter", "Perimeter", "Panjang keliling kontur inti sel.", "Seperti panjang tali yang melingkari inti."),
    ("area", "Area", "Luas penampang inti sel.", "Makin besar inti, makin besar area."),
    ("smoothness", "Smoothness", "Seberapa mulus tepi inti, diukur dari variasi lokal panjang jari-jari.", "Tepi halus seperti kelereng, tepi kasar seperti batu."),
    ("compactness", "Compactness", "Seberapa padat bentuknya, dihitung dari keliling² ÷ luas − 1.", "Lingkaran sempurna punya nilai paling kecil."),
    ("concavity", "Concavity", "Seberapa dalam lekukan ke arah dalam (cekung) pada kontur.", "Seperti bekas gigitan pada kue bundar."),
    ("concave points", "Concave points", "Jumlah titik cekung pada kontur inti sel.", "Berapa banyak bekas gigitan yang ada."),
    ("symmetry", "Symmetry", "Seberapa simetris bentuk inti sel.", "Kalau dilipat dua, apakah kedua sisinya pas?"),
    ("fractal dimension", "Fractal dimension", "Kerumitan garis tepi (pendekatan garis pantai) dikurangi 1.", "Makin berliku tepinya, makin tinggi nilainya."),
]
WD_STATS = [
    ("mean", "Mean", "rata-rata dari semua inti sel pada satu gambar"),
    ("SE", "SE (standard error)", "seberapa bervariasi nilainya antar inti sel"),
    ("worst", "Worst", "rata-rata tiga nilai terbesar, yaitu kondisi paling ekstrem"),
]

DS_META = {
    "WDBC": dict(
        icon="microscope", color=TURQ, soft="#F0FDFA", tagline="Kanker payudara · citra mikroskop",
        one_liner="Dari foto sel hasil jarum halus, tebak apakah benjolan itu jinak atau ganas.",
        row="1 baris = 1 pasien (1 benjolan payudara)",
        cols="Kolom = ukuran dan bentuk inti sel yang dihitung otomatis dari foto",
        class_names=["Benign (jinak)", "Malignant (ganas)"],
        analogy="Bayangkan dokter patologi melihat bentuk inti sel: ganas biasanya lebih besar dan tepinya tidak beraturan. "
                "Komputer mengukur hal yang sama, tetapi dalam 30 angka sekaligus.",
    ),
    "SPECTF": dict(
        icon="heart", color=BLUE, soft="#F1EAFF", tagline="Jantung · pemindaian SPECT",
        one_liner="Dari pemindaian aliran darah ke otot jantung, tebak apakah jantung pasien normal atau abnormal.",
        row="1 baris = 1 pasien",
        cols="Kolom = seberapa banyak aliran darah terdeteksi di 22 area jantung, saat istirahat dan saat diberi beban",
        class_names=["Normal", "Abnormal"],
        analogy="Seperti membandingkan aliran air di 22 pipa saat keran pelan (Rest) dan saat dibuka penuh (Stress). "
                "Kalau ada pipa yang alirannya turun drastis saat dibuka penuh, ada yang tersumbat.",
    ),
    "Leukemia": dict(
        icon="dna", color=LAV, soft="#F1EAFF", tagline="Leukemia · ekspresi gen",
        one_liner="Dari aktivitas ribuan gen, tebak apakah leukemia pasien jenis ALL atau AML.",
        row="1 baris = 1 pasien leukemia",
        cols="Kolom = tingkat aktivitas (ekspresi) 5.147 gen yang diukur serentak oleh microarray",
        class_names=["ALL", "AML"],
        analogy="Seperti panel 5.147 lampu indikator: tiap lampu menunjukkan seberapa aktif satu gen. "
                "Pasien ALL dan AML punya pola lampu yang berbeda, tetapi hanya segelintir lampu yang benar-benar menentukan.",
    ),
}


def _feat_num(raw: str) -> int | None:
    m = re.search(r"(\d+)$", str(raw))
    return int(m.group(1)) if m else None


def feat_meaning(ds: str, raw: str) -> str:
    """Penjelasan satu kalimat tentang arti sebuah fitur (dipakai di tabel fitur terpilih)."""
    j = _feat_num(raw)
    if j is None:
        return ""
    if ds == "WDBC" and 1 <= j <= 30:
        i = j - 1
        meas, stat = WD_MEASURES[i % 10], WD_STATS[i // 10]
        return f"{meas[2]} Nilai ini adalah {stat[2]}."
    if ds == "SPECTF" and 1 <= j <= 44:
        roi, cond = (j + 1) // 2, ("Rest (istirahat)" if j % 2 else "Stress (diberi beban)")
        return f"Intensitas area jantung ke-{roi} saat {cond}. Makin tinggi, makin banyak aliran darah terdeteksi di area itu."
    if ds == "Leukemia":
        return f"Tingkat ekspresi gen/probe nomor {j} pada microarray. Nama gennya tidak disertakan di dataset ini."
    return ""



# ═════════════════════════════════════════════════════════════════════════════
# CSS — modern fintech-style: kartu putih membulat, aksen lime, kontras tinggi
# ═════════════════════════════════════════════════════════════════════════════
FONT_UI = "'Plus Jakarta Sans', Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500&display=swap');

:root{
  --ink:#030712; --act:#030712; --act-d:#171717; --navy:#171717; --pink:#2A8FA8; --teal:#8E6BE0; --body:#4B5563; --muted:#5F6880; --line:#E5E7EB; --line2:#DADDE4;
  --bg:#E9ECF2; --card:#FFFFFF; --lime:#E5D6FF; --lime-s:#EAF8FC; --lime-d:#1F6F85;
  --primary:#030712; --primary-d:#171717; --primary-s:#F1EAFF;
  --ga:#030712; --sa:#2A8FA8; --hy:#8E6BE0; --teal:#8E6BE0; --rose:#2A8FA8;
  --ok:#2F6B12; --ok-s:#E3F7D6; --bad:#B45309; --bad-s:#FFF1CD; --warn:#B45309; --warn-s:#FFF1CD; --info-s:#F1EAFF;
  --ui:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;
  --mono:'Inter',system-ui,sans-serif;
  --r:18px; --sh:0 0 0 1px rgba(3,7,18,.06),0 8px 24px -12px rgba(3,7,18,.14);
}

/* ── Dasar ───────────────────────────────────────────── */
.stApp{background:var(--bg);color:var(--ink);font-family:var(--ui)}
.stApp,.stApp p,.stApp li,.stApp label,.stApp input,.stApp td,.stApp th,.stApp button,.stApp textarea,.stApp [data-baseweb]{font-family:var(--ui)}
.stApp [data-testid="stMarkdownContainer"] p,.stApp [data-testid="stMarkdownContainer"] li{color:var(--body);line-height:1.65;font-size:1rem}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{font-family:var(--ui);color:var(--ink);font-weight:500;letter-spacing:-.005em}
.stApp [data-testid="stHeaderActionElements"]{display:none}
[data-testid="stDecoration"],[data-testid="stAppDeployButton"],#MainMenu,footer{display:none!important}
header[data-testid="stHeader"]{background:transparent!important}
[data-testid="stExpandSidebarButton"],[data-testid="collapsedControl"]{
  display:flex!important;visibility:visible!important;opacity:1!important;background:#fff!important;
  border:none!important;border-radius:12px!important;box-shadow:var(--sh)!important;color:var(--ink)!important}
html{font-size:15px}
.block-container{max-width:1360px;padding-top:.9rem;padding-bottom:2rem}
.stApp code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.85em;background:#EFEAE3;color:var(--ink);padding:.1rem .4rem;border-radius:7px}
a{color:var(--primary-d)}
:focus-visible{outline:3px solid #C9B3F5!important;outline-offset:2px!important}

[data-testid="stVerticalBlock"]{gap:.7rem}
/* ── Sidebar ─────────────────────────────────────────── */
section[data-testid="stSidebar"]{background:#fff!important;border-right:none!important;box-shadow:1px 0 0 var(--line)}
section[data-testid="stSidebar"] .block-container{padding:1.4rem 1rem 1rem}
.brand{display:flex;align-items:center;gap:.7rem;padding:.1rem .3rem 1.1rem;margin-bottom:.4rem}
.brand-mark{width:40px;height:40px;border-radius:13px;background:var(--act);display:grid;grid-template-columns:repeat(3,1fr);gap:4px;padding:9px;flex:none}
.brand-mark i{display:block;border-radius:50%;background:#171717}
.brand-mark i.on{background:var(--lime)}
.brand-t{font-size:1.1rem;font-weight:500;color:var(--ink);letter-spacing:-.005em;line-height:1.15}
.brand-s{font-size:.78rem;color:var(--muted);font-weight:500}
.sb-lbl{font-size:.82rem;color:var(--muted);font-weight:500;margin:1.2rem 0 .5rem .3rem}

section[data-testid="stSidebar"] .st-key-nav [data-testid="stWidgetLabel"]{display:none!important}
section[data-testid="stSidebar"] .st-key-nav [role="radiogroup"]{gap:.2rem}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"]{display:flex!important;align-items:center;gap:.7rem;padding:.7rem .85rem;margin:0;border-radius:14px;cursor:pointer;width:100%;transition:background .15s}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"]>div>div:first-child{display:none!important}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"]::before{content:"";width:19px;height:19px;flex:none;background-color:#6B7280;
  -webkit-mask-repeat:no-repeat;mask-repeat:no-repeat;-webkit-mask-position:center;mask-position:center;-webkit-mask-size:contain;mask-size:contain}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"] p{font-size:.94rem;font-weight:500;color:var(--body);margin:0}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"]:hover{background:#F8F5F1}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"][data-selected="true"]{background:var(--act)}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"][data-selected="true"] p{color:#fff!important;font-weight:500!important}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"][data-selected="true"]::before{background-color:var(--lime)}
section[data-testid="stSidebar"] .st-key-nav [role="radiogroup"]>div:nth-child(1) label::before{-webkit-mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cpath d=%22M3 11l9-8 9 8%22/%3E%3Cpath d=%22M5 10v10h14V10%22/%3E%3C/svg%3E");mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cpath d=%22M3 11l9-8 9 8%22/%3E%3Cpath d=%22M5 10v10h14V10%22/%3E%3C/svg%3E")}
section[data-testid="stSidebar"] .st-key-nav [role="radiogroup"]>div:nth-child(2) label::before{-webkit-mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cellipse cx=%2212%22 cy=%225%22 rx=%228%22 ry=%223%22/%3E%3Cpath d=%22M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5%22/%3E%3Cpath d=%22M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6%22/%3E%3C/svg%3E");mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cellipse cx=%2212%22 cy=%225%22 rx=%228%22 ry=%223%22/%3E%3Cpath d=%22M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5%22/%3E%3Cpath d=%22M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6%22/%3E%3C/svg%3E")}
section[data-testid="stSidebar"] .st-key-nav [role="radiogroup"]>div:nth-child(3) label::before{-webkit-mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Ccircle cx=%2212%22 cy=%2212%22 r=%223%22/%3E%3Ccircle cx=%225%22 cy=%226%22 r=%222%22/%3E%3Ccircle cx=%2219%22 cy=%227%22 r=%222%22/%3E%3Ccircle cx=%226%22 cy=%2219%22 r=%222%22/%3E%3Ccircle cx=%2218%22 cy=%2218%22 r=%222%22/%3E%3C/svg%3E");mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Ccircle cx=%2212%22 cy=%2212%22 r=%223%22/%3E%3Ccircle cx=%225%22 cy=%226%22 r=%222%22/%3E%3Ccircle cx=%2219%22 cy=%227%22 r=%222%22/%3E%3Ccircle cx=%226%22 cy=%2219%22 r=%222%22/%3E%3Ccircle cx=%2218%22 cy=%2218%22 r=%222%22/%3E%3C/svg%3E")}
section[data-testid="stSidebar"] .st-key-nav [role="radiogroup"]>div:nth-child(4) label::before{-webkit-mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cline x1=%224%22 y1=%2221%22 x2=%224%22 y2=%2214%22/%3E%3Cline x1=%224%22 y1=%2210%22 x2=%224%22 y2=%223%22/%3E%3Cline x1=%2212%22 y1=%2221%22 x2=%2212%22 y2=%2212%22/%3E%3Cline x1=%2212%22 y1=%228%22 x2=%2212%22 y2=%223%22/%3E%3Cline x1=%2220%22 y1=%2221%22 x2=%2220%22 y2=%2216%22/%3E%3Cline x1=%2220%22 y1=%2212%22 x2=%2220%22 y2=%223%22/%3E%3Cline x1=%221%22 y1=%2214%22 x2=%227%22 y2=%2214%22/%3E%3Cline x1=%229%22 y1=%228%22 x2=%2215%22 y2=%228%22/%3E%3Cline x1=%2217%22 y1=%2216%22 x2=%2223%22 y2=%2216%22/%3E%3C/svg%3E");mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cline x1=%224%22 y1=%2221%22 x2=%224%22 y2=%2214%22/%3E%3Cline x1=%224%22 y1=%2210%22 x2=%224%22 y2=%223%22/%3E%3Cline x1=%2212%22 y1=%2221%22 x2=%2212%22 y2=%2212%22/%3E%3Cline x1=%2212%22 y1=%228%22 x2=%2212%22 y2=%223%22/%3E%3Cline x1=%2220%22 y1=%2221%22 x2=%2220%22 y2=%2216%22/%3E%3Cline x1=%2220%22 y1=%2212%22 x2=%2220%22 y2=%223%22/%3E%3Cline x1=%221%22 y1=%2214%22 x2=%227%22 y2=%2214%22/%3E%3Cline x1=%229%22 y1=%228%22 x2=%2215%22 y2=%228%22/%3E%3Cline x1=%2217%22 y1=%2216%22 x2=%2223%22 y2=%2216%22/%3E%3C/svg%3E")}
section[data-testid="stSidebar"] .st-key-nav [role="radiogroup"]>div:nth-child(5) label::before{-webkit-mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cpath d=%22M3 3v18h18%22/%3E%3Cpath d=%22M7 14l4-4 3 3 5-6%22/%3E%3C/svg%3E");mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cpath d=%22M3 3v18h18%22/%3E%3Cpath d=%22M7 14l4-4 3 3 5-6%22/%3E%3C/svg%3E")}
section[data-testid="stSidebar"] .st-key-nav [role="radiogroup"]>div:nth-child(6) label::before{-webkit-mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cpath d=%22M8 3L4 7l4 4%22/%3E%3Cpath d=%22M4 7h16%22/%3E%3Cpath d=%22M16 21l4-4-4-4%22/%3E%3Cpath d=%22M20 17H4%22/%3E%3C/svg%3E");mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cpath d=%22M8 3L4 7l4 4%22/%3E%3Cpath d=%22M4 7h16%22/%3E%3Cpath d=%22M16 21l4-4-4-4%22/%3E%3Cpath d=%22M20 17H4%22/%3E%3C/svg%3E")}
section[data-testid="stSidebar"] .st-key-nav [role="radiogroup"]>div:nth-child(7) label::before{-webkit-mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Ccircle cx=%2212%22 cy=%228%22 r=%226%22/%3E%3Cpath d=%22M15.5 12.9L17 22l-5-3-5 3 1.5-9.1%22/%3E%3C/svg%3E");mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Ccircle cx=%2212%22 cy=%228%22 r=%226%22/%3E%3Cpath d=%22M15.5 12.9L17 22l-5-3-5 3 1.5-9.1%22/%3E%3C/svg%3E")}
section[data-testid="stSidebar"] .st-key-nav [role="radiogroup"]>div:nth-child(8) label::before{-webkit-mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cpath d=%22M4 19.5A2.5 2.5 0 0 1 6.5 17H20%22/%3E%3Cpath d=%22M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z%22/%3E%3C/svg%3E");mask-image:url("data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22black%22 stroke-width=%222%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22%3E%3Cpath d=%22M4 19.5A2.5 2.5 0 0 1 6.5 17H20%22/%3E%3Cpath d=%22M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z%22/%3E%3C/svg%3E")}


/* ── Header halaman ──────────────────────────────────── */
.stepper{display:flex;align-items:center;gap:.3rem;background:#fff;border-radius:999px;padding:.3rem .45rem;margin-bottom:.8rem;overflow-x:auto;box-shadow:var(--sh)}
.stp{display:flex;align-items:center;gap:.5rem;flex:none;padding:.3rem .8rem .3rem .3rem;border-radius:999px}
.stp .dot{width:26px;height:26px;border-radius:50%;display:grid;place-items:center;font-size:.76rem;font-weight:500;background:#F8F5F1;color:var(--muted)}
.stp .tx{font-size:.84rem;font-weight:500;color:var(--muted);white-space:nowrap}
.stp.active{background:var(--act)}
.stp.active .dot{background:var(--lime);color:var(--ink)}
.stp.active .tx{color:#fff;font-weight:500}
.stp.done .dot{background:var(--lime-s);color:var(--lime-d)}
.stp.done .tx{color:var(--body)}
.stp-line{flex:1;min-width:10px;height:2px;background:var(--line);border-radius:2px}

.eyebrow{display:block;font-size:.95rem;font-weight:500;color:var(--act);margin-bottom:.35rem}
.page-h h1{font-size:2.1rem;line-height:1.1;margin:0 0 .45rem;color:var(--ink);font-weight:500;letter-spacing:-.005em}
.page-h .lead{font-size:1.04rem;color:var(--body);line-height:1.7;max-width:780px;margin:0}
.page-h{margin:.2rem 0 .9rem}
.chips{display:flex;flex-wrap:wrap;gap:.45rem;margin:.9rem 0 .4rem}
.chip{display:inline-flex;align-items:center;gap:.4rem;background:#fff;color:var(--ink);padding:.3rem .8rem;border-radius:999px;font-size:.9rem;font-weight:500;box-shadow:0 1px 2px rgba(3,7,18,.06)}
.chip .d{width:9px;height:9px;border-radius:50%;display:inline-block}
.chip.soft{background:var(--lime-s);color:var(--lime-d)}

/* ── Callout ─────────────────────────────────────────── */
.callout{display:block;border-radius:14px;padding:.85rem 1.1rem;margin:.4rem 0 .8rem;background:#fff;box-shadow:var(--sh),inset 0 0 0 1px color-mix(in srgb,var(--cc,#030712) 16%,transparent);background:linear-gradient(165deg,color-mix(in srgb,var(--cc,#030712) 8%,#fff),#fff 65%)}
.callout .ci{display:none}
.callout>div:last-child>b:first-child{display:block;color:var(--ink);font-size:1.02rem;font-weight:500;margin-bottom:.1rem}
.callout span.tx b{color:var(--ink)}
.callout span.tx{font-size:.98rem;color:var(--body);line-height:1.65}
.callout.tip{--cc:#2A8FA8;background:#EAF8FC;box-shadow:none}
.callout.warn{--cc:#D4A017;background:#FFF1CD;box-shadow:none}
.callout.ok{--cc:#8E6BE0;background:#F1EAFF;box-shadow:none}
.callout.info{--cc:#030712;background:#F1EAFF;box-shadow:none}

/* ── Kartu & KPI ─────────────────────────────────────── */
.card{background:#fff;border-radius:var(--r);padding:1.05rem 1.2rem;box-shadow:var(--sh);margin-bottom:.8rem}
.card-h{display:flex;justify-content:space-between;align-items:baseline;gap:.6rem;margin-bottom:.8rem;flex-wrap:wrap}
.card-h h3{font-size:1.1rem;font-weight:500;margin:0;color:var(--ink);letter-spacing:-.005em}
.card-h>span{font-size:.9rem;color:var(--muted);font-weight:500}
.card-h h3 span,.mcard h4 span{font:inherit!important;color:inherit!important}
.card p{font-size:.94rem;color:var(--body);line-height:1.7;margin:.25rem 0}
.card .small,.small{font-size:.92rem;color:var(--muted);line-height:1.6}

.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.8rem;margin:.2rem 0 .8rem}
.kpi{background:#fff;border-radius:var(--r);padding:.95rem 1.1rem;box-shadow:var(--sh)}
.kpi-top{display:flex;align-items:center;gap:.6rem;color:var(--body);font-size:.95rem;font-weight:500}
.kpi-top .ic{width:34px;height:34px;border-radius:50%;display:grid;place-items:center;background:var(--bgc,#F8F5F1);color:var(--c,#030712)}
.kpi-v{font-size:1.75rem;font-weight:500;color:var(--ink);letter-spacing:-.005em;line-height:1.1;margin:.45rem 0 .15rem;font-variant-numeric:tabular-nums}
.kpi-s{font-size:.92rem;color:var(--muted);line-height:1.5}
.kpi-s b{color:var(--ink)}

div[class*="st-key-chartcard"]{background:#fff;border-radius:var(--r);padding:.9rem 1.1rem .4rem;box-shadow:var(--sh);margin-bottom:.8rem}
.ct{font-size:1.08rem;font-weight:500;color:var(--ink);margin:0 0 .2rem;letter-spacing:-.005em}
.cs{font-size:.95rem;color:var(--muted);margin:0 0 .5rem;line-height:1.55}
.cs b{color:var(--body)}

.lg{display:flex;flex-wrap:wrap;gap:.3rem 1rem;margin:.1rem 0 .3rem}
.lg span{display:inline-flex;align-items:center;gap:.38rem;font-size:.8rem;font-weight:500;color:var(--body)}
.lg b{font-size:.78rem;line-height:1}
.lg i.d{display:inline-block;width:18px;height:0;border-top:2.5px dashed}
/* Panel kontrol eksperimen (rail kiri, menempel saat scroll) */
div[class*="st-key-picker"]{background:#fff;border-radius:var(--r);padding:1rem 1.05rem 1.05rem;box-shadow:var(--sh);margin-bottom:.8rem}
div[data-testid="stColumn"]:has(div[class*="st-key-picker"]){position:sticky;top:3.4rem;align-self:flex-start;max-height:calc(100vh - 4rem);overflow-y:auto;scrollbar-width:thin;padding-bottom:.5rem}
.pk-h{display:flex;align-items:center;gap:.5rem;margin:.65rem 0 .3rem}
.pk-h:first-child{margin-top:.2rem}
.pk-n{width:22px;height:22px;border-radius:50%;background:var(--act);color:var(--lime);display:grid;place-items:center;font-size:.8rem;font-weight:500;flex:none}
.pk-t{font-size:.9rem;font-weight:500;color:var(--ink)}
.pk-s{font-size:.9rem;color:var(--muted);margin:-.15rem 0 .4rem 2rem;line-height:1.45}
.pk-sub{font-size:.88rem;font-weight:500;color:var(--ink);margin:.8rem 0 .15rem;padding-top:.5rem;border-top:1px solid #EFEAE3}
.pk-pl{font-size:.86rem;font-weight:500;color:var(--ink);margin:.55rem 0 .15rem}
.pk-pd{font-size:.86rem;color:var(--muted);line-height:1.4;margin:0 0 .3rem}
.lock{display:inline-flex;align-items:center;gap:.4rem;background:#F8F5F1;color:var(--body);font-size:.86rem;font-weight:500;padding:.4rem .85rem;border-radius:999px}
.lock svg{color:var(--muted)}
.lock em{font-style:normal;color:var(--muted);font-weight:500;font-size:.76rem}
.pk-sum{background:#F8F5F1;border-radius:14px;padding:.8rem 1rem;font-size:.94rem;color:var(--body);line-height:1.65;margin-top:.9rem}
.pk-sum b{color:var(--ink)}

.sec-h{margin:1.25rem 0 .6rem}
.sec-h h2{font-size:1.4rem;font-weight:500;color:var(--ink);margin:0;letter-spacing:-.005em}
.sec-h p{font-size:.97rem;color:var(--body);margin:.35rem 0 0;line-height:1.65;max-width:820px}
.sec-h .nm{display:inline-grid;place-items:center;width:30px;height:30px;border-radius:50%;background:var(--act);color:var(--lime);font-size:.82rem;font-weight:500;margin-right:.65rem;vertical-align:middle}

/* Hero */
.hero{background:linear-gradient(135deg,#030712 0%,#6B7280 55%,#6B7280 100%);border-radius:28px;padding:2rem 2.3rem;margin-bottom:1.1rem;color:#fff;position:relative;overflow:hidden;box-shadow:0 18px 40px rgba(3,7,18,.28)}
.hero::before,.hero::after{content:"";position:absolute;border-radius:50%;background:rgba(255,255,255,.08);pointer-events:none}
.hero::before{width:340px;height:340px;right:-90px;top:-130px;animation:drift 14s ease-in-out infinite}
.hero::after{width:220px;height:220px;left:38%;bottom:-120px;background:rgba(255,255,255,.06);animation:drift 18s ease-in-out infinite reverse}
@keyframes drift{0%,100%{transform:translate(0,0)}50%{transform:translate(-22px,16px)}}
.hero .ey{display:inline-block;font-size:.8rem;font-weight:500;color:#fff;background:rgba(255,255,255,.16);backdrop-filter:blur(4px);padding:.3rem .8rem;border-radius:999px;margin-bottom:1.1rem}
.hero h1{font-size:2.6rem;line-height:1.08;margin:0 0 .8rem;color:#fff!important;font-weight:500;letter-spacing:-.005em;max-width:560px}
.hero h1 em{font-style:normal;color:var(--lime);background:linear-gradient(90deg,#E5D6FF,#D9C7FA);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.hero p{font-size:.98rem;line-height:1.7;color:#E5D6FF!important;margin:0;max-width:620px}
.hero p b{color:#fff}
.hero-stats{display:flex;flex-wrap:wrap;gap:.6rem;margin-top:1.2rem}
.hero-stats div{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12);border-radius:16px;padding:.55rem .95rem;min-width:104px}
.hero-stats b{display:block;font-size:1.35rem;color:#fff;font-weight:500;letter-spacing:-.005em}
.hero-stats span{font-size:.78rem;color:#E5D6FF;font-weight:500}

/* Peta langkah */
div[class*="st-key-route_"]:not([class*="route_btn"]){background:#fff;border-radius:22px;padding:.9rem 1rem .8rem;box-shadow:var(--sh);transition:box-shadow .2s,transform .2s}
div[class*="st-key-route_"]:not([class*="route_btn"]):hover{box-shadow:0 14px 34px rgba(3,7,18,.12);transform:translateY(-3px)}
.rt-n{display:block;font-size:.88rem;font-weight:500;color:var(--act);margin-bottom:.25rem}
.rt-t{font-size:1.06rem;font-weight:500;color:var(--ink);margin-bottom:.25rem;letter-spacing:-.005em}
.rt-d{font-size:.95rem;color:var(--muted);line-height:1.5;min-height:3.3rem;margin-bottom:.35rem}

/* Kartu metode */
.mcard{background:#fff;border-radius:var(--r);padding:1rem 1.1rem;box-shadow:var(--sh);height:100%}
.mcard h4{margin:0 0 .2rem;font-size:1.1rem;color:var(--ink);display:flex;align-items:center;gap:.55rem}
.mcard h4::before{content:"";width:12px;height:12px;border-radius:50%;background:var(--c);flex:none}
.mcard .tg{font-size:.95rem;color:var(--muted);margin-bottom:.7rem}
.mcard ul{margin:.4rem 0 0 1.1rem;padding:0}
.mcard li{font-size:.9rem;color:var(--body);line-height:1.65;margin-bottom:.2rem}
.mrow{display:flex;justify-content:space-between;align-items:baseline;padding:.5rem 0;border-bottom:1px solid #EFEAE3;font-size:1rem}
.mrow span{color:var(--body);font-weight:500}.mrow b{font-weight:500;color:var(--ink);font-size:1.08rem;font-variant-numeric:tabular-nums}
.mwin{color:var(--c);font-weight:500;font-size:.95rem;line-height:1.55}
.ftbl th,.ftbl td{border-left:0!important;border-right:0!important}
.stApp table{border:none}
.analogy{background:var(--lime-s);border-radius:18px;padding:.85rem 1.05rem;font-size:.92rem;color:#1F6F85;line-height:1.65;margin:.6rem 0}
.analogy b{color:#1F6F85}

/* Tabel */
.ftbl{width:100%;border-collapse:collapse;font-size:.96rem}
.ftbl th{text-align:left;font-size:.88rem;font-weight:500;color:var(--ink);padding:.55rem .7rem .65rem;border-bottom:2px solid #E5E7EB;background:none}
.ftbl td{padding:.75rem .7rem;border-bottom:1px solid #EFEAE3;color:var(--ink);font-weight:500;vertical-align:top;line-height:1.5;font-size:.96rem}
.ftbl tbody tr:hover td{background:#F8F5F1}
.ftbl tr:last-child td{border-bottom:none}
.ftbl .sub{font-size:.9rem;color:var(--muted);font-weight:400}
.ftbl td b{font-weight:500}
.fdot{min-width:30px;height:28px;padding:0 .5rem;border-radius:999px;display:inline-grid;place-items:center;font-family:var(--mono);font-size:.76rem;font-weight:500;background:#F8F5F1;color:var(--ink)}
.tag-on{display:inline-block;padding:.1rem .55rem;border-radius:8px;font-size:.8rem;font-weight:500;background:#F1EAFF;color:#171717}
.bar{height:8px;border-radius:99px;background:#EFEAE3;overflow:hidden;min-width:70px}
.bar i{display:block;height:100%;border-radius:99px}

/* Skor ringkas */
.goal-item{padding:.7rem 0;border-bottom:1px solid #F8F5F1}
.goal-item:last-child{border-bottom:none}
.goal-top{display:flex;justify-content:space-between;align-items:center;gap:.6rem;margin-bottom:.5rem}
.goal-left{display:flex;align-items:center;gap:.7rem}
.goal-ic{width:34px;height:34px;border-radius:50%;display:grid;place-items:center;background:var(--bgc,#F8F5F1);color:var(--c,#030712);flex:none}
.goal-t{font-size:.93rem;font-weight:500;color:var(--ink);line-height:1.2}
.goal-s{font-size:.9rem;color:var(--muted)}
.goal-pct{font-size:1rem;font-weight:500;color:var(--ink);font-variant-numeric:tabular-nums}
.segs{display:grid;grid-template-columns:repeat(10,1fr);gap:4px}
.seg{height:8px;border-radius:99px;background:#EFEAE3}
.seg.on{background:var(--c,#030712)}

/* Pipeline */
.pipe{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.8rem;margin:.4rem 0 1.1rem}
.pstep{background:#fff;border-radius:20px;padding:1rem 1.05rem;box-shadow:var(--sh)}
.pnum{display:inline-block;padding:.12rem .6rem;border-radius:999px;font-size:.8rem;font-weight:500;color:#fff;background:var(--c,#030712);margin-bottom:.5rem}
.pstep b{display:block;font-size:.94rem;font-weight:500;color:var(--ink);margin-bottom:.15rem}
.pstep span{display:block;font-size:.92rem;color:var(--muted);line-height:1.55}

/* Bit */
.hero-bits-wrap{background:#fff;border-radius:20px;padding:1rem 1.1rem;margin:.5rem 0 1rem;overflow-x:auto}
.hero-bits-grid{display:flex;flex-wrap:wrap;gap:7px;align-items:center}
.hbit{width:42px;height:48px;border-radius:13px;display:inline-flex;flex-direction:column;align-items:center;justify-content:center;background:#F8F5F1;border:1.5px solid #E5E7EB;color:#4B5563;cursor:default}
.hbit .bv{font-family:var(--mono);font-size:1.1rem;font-weight:500;line-height:1}
.hbit .bi{font-family:var(--mono);font-size:.6rem;font-weight:500;margin-top:2px;color:#6B7280}
.hbit.on{background:var(--act);border-color:var(--ink);color:var(--lime)}
.hbit.on .bi{color:#9CA3AF}
.op-row{display:flex;align-items:center;gap:.75rem;margin:.45rem 0;white-space:nowrap}
.op-lbl{width:120px;flex:none;font-size:.86rem;font-weight:500;color:var(--ink)}
.op-strip{display:inline-flex;gap:5px}
.obit{width:34px;height:38px;border-radius:11px;display:inline-flex;flex-direction:column;align-items:center;justify-content:center;font-family:var(--mono);font-size:.95rem;font-weight:500;background:#F8F5F1;border:1.5px solid #E5E7EB;color:#4B5563}
.obit .oi{font-size:.55rem;font-weight:500;margin-top:1px;color:#6B7280}
.obit.b1{background:#171717;border-color:#171717;color:#fff}.obit.b1 .oi{color:#D1D5DB}
.obit.p1{background:#F1EAFF;border-color:#E5D6FF;color:#171717}
.obit.p1.b1{background:#030712;border-color:#171717;color:#fff}
.obit.p2{background:#EAF8FC;border-color:#BFE6F0;color:#1F6F85}
.obit.p2.b1{background:#2A8FA8;border-color:#1F6F85;color:#fff}
.obit.sw{outline:3px solid #D9C7FA;outline-offset:1px}
.obit.add{background:#8E6BE0;border-color:#2F6B12;color:#fff}.obit.add .oi{color:#E3F7D6}
.obit.del{background:#B45309;border-color:#B45309;color:#fff}.obit.del .oi{color:#FFF1CD}
.obit.mk{background:#F1EAFF;border-color:#D9C7FA;color:#5B3FB0;font-size:.9rem}
.obit.dim{background:transparent;border-color:transparent;color:#9CA3AF}

.arena{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.7rem;margin:.4rem 0}
.tcard{min-width:0;overflow:hidden;background:#fff;border:1.5px solid var(--line);border-radius:16px;padding:.65rem .75rem;text-align:center}
.tcard.win{background:var(--lime-s);border-color:var(--lime);box-shadow:0 6px 18px rgba(42,143,168,.2)}
.tcard .tid{font-family:var(--mono);font-size:.8rem;font-weight:500;color:var(--muted)}
.tcard .tfit{font-size:1.2rem;font-weight:500;color:var(--ink);margin:.15rem 0;font-variant-numeric:tabular-nums}
.tcard .tmeta{font-size:.9rem;color:var(--body)}
.tcard .twtag{display:block;width:fit-content;max-width:100%;margin:.5rem auto 0;padding:.12rem .45rem;border-radius:999px;font-size:.74rem;font-weight:500;background:var(--act);color:#fff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.vrow{margin:.6rem 0}
.vtop{display:flex;justify-content:space-between;font-size:.88rem;font-weight:500;color:var(--ink);margin-bottom:.3rem}
.vtrack{height:12px;border-radius:999px;background:#EFEAE3;overflow:hidden}
.vfill{height:100%;border-radius:999px}
.gauge-bar{position:relative;height:16px;border-radius:999px;background:#EFEAE3;margin:.8rem 0 .45rem}
.gauge-fill{height:100%;border-radius:999px;background:linear-gradient(90deg,#C9B3F5,#030712)}
.gauge-pin{position:absolute;top:-6px;width:4px;height:28px;border-radius:4px;background:var(--act);transform:translateX(-50%)}
.leg{display:flex;flex-wrap:wrap;gap:.9rem;align-items:center;font-size:.84rem;font-weight:500;color:var(--body);margin:.45rem 0}
.leg span{display:inline-flex;align-items:center;gap:.4rem}
.leg i{width:12px;height:12px;border-radius:50%;display:inline-block}

/* ── Kontrol Streamlit ───────────────────────────────── */
.stButton>button,.stDownloadButton>button{
  border-radius:999px!important;border:none!important;background:#fff!important;color:var(--ink)!important;
  font-weight:500!important;font-size:.9rem!important;padding:.5rem 1.15rem!important;box-shadow:0 1px 2px rgba(3,7,18,.08),inset 0 0 0 1px var(--line2)!important;transition:all .15s!important}
.stButton>button:hover{box-shadow:0 1px 2px rgba(3,7,18,.08),inset 0 0 0 1.5px var(--act)!important;background:#fff!important}
.stButton>button:disabled{opacity:.4!important}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{
  background:var(--act)!important;color:#fff!important;box-shadow:0 6px 16px rgba(3,7,18,.22)!important}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{background:#171717!important}
.stButton>button[kind="primary"] p,.stButton>button[data-testid="stBaseButton-primary"] p{color:#fff!important}
.stButton>button p{color:inherit}

/* Pills */
[data-testid="stButtonGroup"] button{
  border-radius:999px!important;border:none!important;background:#fff!important;color:var(--body)!important;
  box-shadow:inset 0 0 0 1px var(--line2)!important;
  font-weight:500!important;font-size:.88rem!important;padding:.28rem .85rem!important;min-height:32px!important;transition:all .15s!important}
[data-testid="stButtonGroup"] button p{color:inherit!important;font-weight:500!important;font-size:.88rem!important}
[data-testid="stButtonGroup"] button:hover{box-shadow:inset 0 0 0 1.5px var(--act)!important;color:var(--ink)!important}
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[data-testid$="Active"]{background:var(--act)!important;color:#fff!important;box-shadow:0 4px 12px rgba(3,7,18,.25)!important}
[data-testid="stButtonGroup"] button[aria-checked="true"] p,
[data-testid="stButtonGroup"] button[data-testid$="Active"] p{color:#fff!important}

/* Tabs: segmented pill */
[data-testid="stTabs"]>div:first-of-type{border-bottom:none!important;box-shadow:none!important}
[data-testid="stTabs"] [role="tablist"]{gap:.25rem;background:#EFEAE3;border-radius:999px;padding:.3rem;width:fit-content;max-width:100%;overflow-x:auto;border:none!important;box-shadow:none!important}
[data-testid="stTab"]{font-size:.9rem;font-weight:500;color:var(--muted);padding:.5rem 1.1rem;border-radius:999px!important;height:auto;background:transparent}
[data-testid="stTab"] p{color:inherit!important;font-weight:inherit!important;font-size:.9rem!important;margin:0}
[data-testid="stTab"]:hover{color:var(--ink)}
[data-testid="stTab"][aria-selected="true"]{color:var(--ink)!important;font-weight:500!important;background:#fff!important;box-shadow:0 1px 3px rgba(3,7,18,.14)}
.react-aria-SelectionIndicator{display:none!important}
[data-testid="stTabs"] [role="tabpanel"]{padding-top:.7rem}

[data-testid="stExpander"] details{border:none!important;border-radius:18px!important;background:#fff;box-shadow:var(--sh)}
[data-testid="stExpander"] summary p{font-size:.94rem;font-weight:500;color:var(--ink)}
[data-testid="stSlider"] label p,[data-testid="stSelectbox"] label p,[data-testid="stMultiSelect"] label p,[data-testid="stRadio"] label p,
[data-testid="stCheckbox"] label p,[data-testid="stToggle"] label p,[data-testid="stTextInput"] label p,[data-testid="stPills"] label p,[data-testid="stSegmentedControl"] label p{
  font-size:.88rem!important;font-weight:500!important;color:var(--ink)!important}

[data-testid="stCaptionContainer"],.stCaption{color:var(--muted)!important;font-size:.86rem!important}
div[data-baseweb="select"]>div{border-radius:14px!important;border:none!important;box-shadow:inset 0 0 0 1px var(--line2)!important;background:#fff!important}
[data-testid="stDataFrame"]{border-radius:16px;overflow:hidden;box-shadow:var(--sh)}
[data-testid="stMetric"]{background:#fff;border-radius:20px;padding:1rem 1.2rem;box-shadow:var(--sh)}
[data-testid="stMetricValue"]{font-weight:500;letter-spacing:-.005em}

/* Slider modern */
[data-testid="stSlider"]{padding:.1rem .35rem .2rem}
[data-testid="stSlider"] [role="group"]>div[data-orientation="horizontal"]{position:relative;margin-top:1.55rem;margin-bottom:.2rem}
[data-testid="stSlider"] [role="group"]>div[data-orientation="horizontal"]::before{content:"";position:absolute;left:0;right:0;top:50%;height:8px;transform:translateY(-50%);background:#E2E6F4;border-radius:99px}
[data-testid="stSlider"] [role="group"]>div[data-orientation="horizontal"]>div:first-child{position:relative;z-index:1;height:8px!important;border-radius:99px!important;mix-blend-mode:multiply;background-clip:padding-box}
[data-testid="stSlider"] [role="group"]>div[data-orientation="horizontal"]>div[data-rac][style*="absolute"]{z-index:3;width:26px!important;height:26px!important;border-radius:50%!important;background:#fff!important;
  box-shadow:0 0 0 5px var(--act),0 4px 12px rgba(3,7,18,.45)!important;border:none!important;transition:box-shadow .15s,transform .15s}
[data-testid="stSlider"] [role="group"]>div[data-orientation="horizontal"]>div[data-rac][style*="absolute"]:hover{box-shadow:0 0 0 7px rgba(3,7,18,.9),0 6px 16px rgba(3,7,18,.5)!important}
[data-testid="stSlider"] [role="group"]>div[data-orientation="horizontal"]>div[data-rac][style*="absolute"]:focus-within{box-shadow:0 0 0 5px var(--act),0 0 0 11px rgba(3,7,18,.22)!important}
[data-testid="stSliderThumbValue"]{background:var(--act)!important;border-radius:999px!important;padding:.12rem .65rem!important;top:-2.3rem!important;box-shadow:0 4px 10px rgba(3,7,18,.3)}
[data-testid="stSliderThumbValue"] p,[data-testid="stSliderThumbValue"] *{color:#fff!important;font-weight:500!important;font-size:.8rem!important;font-variant-numeric:tabular-nums}
[data-testid="stSliderTickBar"]{padding-top:.35rem!important}
[data-testid="stSliderTickBar"] p{color:var(--mute,#9CA3AF)!important;font-size:.8rem!important;font-weight:500!important}

/* Footer */
.foot{margin:2.4rem 0 .5rem;padding-top:1.1rem;border-top:1px solid var(--line2);font-size:.92rem;color:var(--muted);line-height:1.7;display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap}
.foot b{color:var(--body)}
div[class*="st-key-nextstep"]{background:var(--navy);border-radius:26px;padding:1.1rem 1.4rem;margin-top:1.4rem}
div[class*="st-key-nextstep"] .stButton>button{box-shadow:none!important}
div[class*="st-key-nextstep"] .stButton>button[kind="primary"],div[class*="st-key-nextstep"] .stButton>button[data-testid="stBaseButton-primary"]{background:var(--lime)!important;color:var(--ink)!important;box-shadow:none!important}
div[class*="st-key-nextstep"] .stButton>button[kind="primary"] p,div[class*="st-key-nextstep"] .stButton>button[data-testid="stBaseButton-primary"] p{color:var(--ink)!important}
div[class*="st-key-nextstep"]{padding:.95rem 1.5rem}
div[class*="st-key-nextstep"] [data-testid="stMarkdownContainer"],div[class*="st-key-nextstep"] [data-testid="stMarkdownContainer"]>*{margin:0!important}
div[class*="st-key-nextstep"] [data-testid="stHorizontalBlock"]{align-items:center!important}
.ns-h{line-height:1.4}
.cmp-sub{font-size:.76rem;font-weight:500;color:var(--muted);margin:.1rem 0 .1rem;letter-spacing:.01em}
.ns-t{font-size:.9rem;font-weight:500;color:var(--lime)}
.ns-h{font-size:1.1rem;font-weight:500;color:#fff;margin-top:.15rem;letter-spacing:-.005em}

/* Ilustrasi dataset & kesimpulan */
.illu{background:#fff;border-radius:var(--r);box-shadow:var(--sh);padding:.8rem .9rem;margin-bottom:.8rem}
.illu svg{width:100%;height:auto;display:block}
.flowrow{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.6rem;margin:.2rem 0 1rem}
.fl{background:#fff;border-radius:18px;padding:.85rem .9rem;box-shadow:var(--sh);position:relative}
.fl .n{font-size:.85rem;font-weight:500;color:var(--act);display:block;margin-bottom:.2rem}
.fl b{display:block;font-size:1rem;color:var(--ink);margin-bottom:.1rem}
.fl span{font-size:.88rem;color:var(--muted);line-height:1.45;display:block}
.take{background:#fff;border-radius:var(--r);padding:1.05rem 1.15rem;box-shadow:var(--sh);height:100%}
.take .big{font-size:2rem;font-weight:500;letter-spacing:-.005em;color:var(--ink);line-height:1.05}
.take .big small{font-size:1rem;font-weight:500;color:var(--muted);letter-spacing:0;margin-left:.2rem}
.take h4{font-size:1.02rem;margin:.6rem 0 .25rem;color:var(--ink)}
.take p{font-size:.97rem;color:var(--body);line-height:1.65;margin:0}
.take.dark{background:var(--navy)}
.take.dark .big{color:var(--lime)}.take.dark h4{color:#fff}.take.dark p{color:#9CA3AF}.take.dark .big small{color:#9CA3AF}

@media(max-width:980px){
  .kpis{grid-template-columns:repeat(2,minmax(0,1fr))}
  .pipe{grid-template-columns:repeat(2,minmax(0,1fr))}
  .flowrow{grid-template-columns:repeat(2,minmax(0,1fr))}
  .arena{grid-template-columns:1fr}
  .page-h h1{font-size:1.9rem}
  .stp .tx{display:none}.stp.active .tx{display:inline}
  div[data-testid="stColumn"]:has(div[class*="st-key-picker"]){position:static;max-height:none}
}
@media(max-width:640px){.kpis{grid-template-columns:1fr}.block-container{padding-left:.9rem;padding-right:.9rem}}
/* Hero beranimasi (Overview) */
.hero2{display:grid;grid-template-columns:1.1fr .9fr;gap:1.2rem;align-items:center}
.hero2 .hl{position:relative;z-index:2}
.hero2 .hl>*{animation:rise .7s cubic-bezier(.2,.7,.2,1) both}
.hero2 .hl>*:nth-child(2){animation-delay:.08s}.hero2 .hl>*:nth-child(3){animation-delay:.16s}.hero2 .hl>*:nth-child(4){animation-delay:.24s}
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
.hr{position:relative;height:250px;z-index:2}
.fc{position:absolute;background:#fff;border-radius:18px;box-shadow:0 14px 30px rgba(3,7,18,.28);animation:bob 6s ease-in-out infinite}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-9px)}}
.fc.ring{left:6%;top:8px;width:172px;padding:.8rem .8rem .7rem;text-align:center;animation-delay:0s}
.fc.ring svg{width:112px;height:112px;display:block;margin:0 auto}
.fc.ring .arc{stroke-dasharray:326.7;stroke-dashoffset:326.7;animation:draw 1.8s .3s cubic-bezier(.3,.7,.2,1) forwards}
@keyframes draw{to{stroke-dashoffset:var(--off)}}
.fc.ring .orb{transform-origin:60px 60px;animation:spin 18s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.fc.ring b{position:absolute;left:0;right:0;top:46px;font-size:1.45rem;font-weight:500;color:#2A8FA8;letter-spacing:-.005em}
.fc.ring b small{display:block;font-size:.62rem;font-weight:500;color:#4B5563;text-transform:uppercase}
.fc.ring span{display:block;margin-top:.3rem;font-size:.76rem;font-weight:500;color:var(--ink)}
.fc.pk{right:2%;top:0;width:172px;padding:.8rem .9rem;background:linear-gradient(135deg,#7CC3D6,#2A8FA8);color:#fff;animation-delay:1.2s}
.fc.nv{right:8%;top:118px;width:168px;padding:.8rem .9rem;background:var(--navy);color:#fff;animation-delay:2.2s}
.fc.pk small,.fc.nv small{display:block;font-size:.66rem;font-weight:500;opacity:.85;line-height:1.25}
.fc.pk b,.fc.nv b{display:block;font-size:1.5rem;font-weight:500;letter-spacing:-.005em;margin-top:.1rem}
.fc.pk i,.fc.nv i{display:block;height:5px;border-radius:9px;background:rgba(255,255,255,.28);margin-top:.5rem;overflow:hidden}
.fc.pk i u,.fc.nv i u{display:block;height:100%;border-radius:9px;background:#fff;animation:grow 2s .6s ease-out both;transform-origin:left}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
.fc.bt{left:0;right:0;bottom:-6px;margin:auto;width:max-content;max-width:100%;padding:.55rem .7rem;display:flex;gap:5px;animation-delay:3s;left:2%;right:auto}
.fc.bt i{width:22px;height:26px;border-radius:8px;background:#F8F5F1;display:grid;place-items:center;font-style:normal;font-family:var(--mono);font-size:.7rem;font-weight:500;color:#4B5563;animation:blink 3.6s ease-in-out infinite}
.fc.bt i.on{background:var(--act);color:#fff}
@keyframes blink{0%,100%{transform:scale(1)}50%{transform:scale(.86);opacity:.55}}
@media(max-width:1000px){.hero2{grid-template-columns:1fr}.hr{display:none}.hero h1{font-size:2rem}}
@media(prefers-reduced-motion:reduce){.hero::before,.hero::after,.fc,.fc *,.hero2 .hl>*{animation:none!important}.fc.ring .arc{stroke-dashoffset:var(--off)}}
/* ── Methodology diagrams ── */
.fcwrap{width:100%;padding:.2rem 0}
.fcwrap svg{width:100%;height:auto;display:block;font-family:'Inter',sans-serif}
.fcwrap.wide svg{min-width:640px}
.fcard .fcwrap{max-width:780px;margin:0 auto}
.fcl{stroke-dasharray:6 5;animation:fcdash 1.4s linear infinite}
@keyframes fcdash{to{stroke-dashoffset:-22}}
@media (prefers-reduced-motion:reduce){.fcl{animation:none}}
.refline{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap;margin:.2rem 0 .8rem;font-size:.95rem;color:var(--muted)}
.refline b{color:var(--ink);font-size:1.05rem;font-weight:500}
.refline .dotc{width:.7rem;height:.7rem;border-radius:50%;display:inline-block}
.msteps{display:flex;flex-direction:column;gap:.15rem}
.mstep{display:flex;gap:.75rem;align-items:flex-start;padding:.55rem .2rem;border-bottom:1px solid #EFEAE3}
.mstep:last-child{border-bottom:0}
.mstep .mn{flex:0 0 1.7rem;height:1.7rem;border-radius:50%;color:#fff;font-weight:500;font-size:.85rem;display:flex;align-items:center;justify-content:center;margin-top:.1rem}
.mstep b{font-weight:500;color:var(--ink);font-size:.98rem}
.mstep p{margin:.1rem 0 0;font-size:.9rem;line-height:1.5;color:var(--muted);font-weight:500}
.plist{margin:.2rem 0 0;padding-left:1.1rem;line-height:1.6;font-size:.94rem}
.plist li{margin-bottom:.35rem}
.fgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:.8rem}
.fcell{background:#F1EAFF;border-radius:14px;padding:.8rem 1rem}
.fcell b{font-weight:500;color:var(--ink)}
.fcell .fml{font-family:var(--mono);font-size:.88rem;background:#fff;border-radius:10px;padding:.5rem .7rem;margin:.4rem 0;color:var(--ink);border:1px solid #E5E7EB}
.fcell p{margin:0;font-size:.88rem;color:var(--muted)}
.fcell .fml{overflow-x:auto}
.fr{display:inline-block;vertical-align:middle;text-align:center;margin:0 .15rem}
.fr>span{display:block;padding:0 .25rem;white-space:nowrap}
.fr>span:first-child{border-bottom:1px solid currentColor}

/* ── Key Takeaways ── */
.khero{display:grid;grid-template-columns:1.6fr 1fr;gap:1.6rem;align-items:center;background:linear-gradient(135deg,#030712 0%,#6B7280 55%,#6B7280 100%);border-radius:28px;padding:2rem 2.2rem;margin-bottom:1.3rem;color:#fff;position:relative;overflow:hidden;box-shadow:0 18px 40px rgba(3,7,18,.26)}
.khero::before{content:"";position:absolute;width:300px;height:300px;border-radius:50%;background:rgba(255,255,255,.07);right:-80px;top:-120px;pointer-events:none}
.khero .ey{display:inline-block;font-size:.8rem;font-weight:500;color:#fff;background:rgba(255,255,255,.16);padding:.3rem .8rem;border-radius:999px;margin-bottom:.9rem}
.khero h1{font-size:2rem;line-height:1.15;margin:0 0 .7rem;color:#fff!important;font-weight:500}
.khero h1 em{font-style:normal;background:linear-gradient(90deg,#E5D6FF,#D9C7FA);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.khero p{font-size:.97rem;line-height:1.65;color:#E5D6FF!important;margin:0}
.khero p b{color:#fff}
.khr{display:grid;gap:.6rem;position:relative}
.kst{background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.22);border-radius:18px;padding:.65rem 1rem;display:flex;align-items:baseline;gap:.7rem}
.kst b{font-size:1.7rem;font-weight:500;color:#fff;min-width:4.3rem}
.kst span{font-size:.88rem;color:#E5D6FF;font-weight:500}
.kgrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem;margin-bottom:.4rem}
.kc{background:#fff;border-radius:22px;padding:1.1rem 1.25rem 1.2rem;box-shadow:var(--sh);display:flex;flex-direction:column}
.kc-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:.7rem}
.kc .kn{width:1.6rem;height:1.6rem;border-radius:50%;background:#F1EAFF;color:#030712;font-weight:500;font-size:.82rem;display:flex;align-items:center;justify-content:center}
.kc .kt{font-size:.74rem;font-weight:500;color:#6B7390;background:#F8F5F1;border-radius:999px;padding:.15rem .6rem}
.kc .kbig{font-size:2.1rem;font-weight:500;color:var(--ink);line-height:1.05;letter-spacing:-.005em}
.kc .kbig small{font-size:.92rem;font-weight:500;color:var(--muted);margin-left:.3rem;letter-spacing:0}
.kc h4{font-size:1.02rem;margin:.65rem 0 .3rem;color:var(--ink)}
.kc p{font-size:.93rem;color:var(--body);line-height:1.6;margin:0}
.kc.dark{background:var(--navy)}
.kc.dark .kbig{color:#fff}.kc.dark h4{color:#fff}.kc.dark p{color:#9CA3AF}.kc.dark .kbig small{color:#9CA3AF}
.kc.dark .kn{background:rgba(255,255,255,.14);color:#fff}.kc.dark .kt{background:rgba(255,255,255,.12);color:#C9CEDC}
.kc.rec h4{margin-top:0}
.pgrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem;margin-bottom:.9rem}
.pcard{border-radius:22px;padding:1.05rem 1.25rem;background:linear-gradient(165deg,color-mix(in srgb,var(--c) 9%,#fff) 0%,#fff 62%);box-shadow:var(--sh),inset 0 0 0 1px color-mix(in srgb,var(--c) 14%,transparent)}
.pcard .pname{font-weight:500;color:var(--c);font-size:.92rem}
.pcard .pbig{font-size:2.2rem;font-weight:500;color:var(--ink);line-height:1.1;margin:.2rem 0}
.pcard .pbig small{font-size:.95rem;color:var(--muted);font-weight:500}
.pcard .plab{font-size:.9rem;color:var(--body);line-height:1.5}
.pcard .pfoot{font-size:.88rem;color:var(--muted);margin-top:.55rem;padding-top:.55rem;border-top:1px solid #EFEAE3;line-height:1.5}
.sgrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem;align-items:stretch}
.sgrid .card{margin:0}
.sens .card-h h3{display:flex;align-items:center;gap:.5rem}
.sens .dotc{width:.7rem;height:.7rem;border-radius:50%;display:inline-block}
.srow{padding:.55rem 0;border-bottom:1px solid #EFEAE3}
.srow:last-child{border-bottom:0}
.srow .sl{display:flex;justify-content:space-between;font-size:.92rem;margin-bottom:.3rem}
.srow .sl b{color:var(--ink)}.srow .sl span{color:var(--muted);font-weight:500;font-size:.84rem}
.sbar{height:.55rem;border-radius:999px;background:#F8F5F1;overflow:hidden}
.sbar i{display:block;height:100%;border-radius:999px}
.srow .sn{font-size:.82rem;color:var(--muted);margin-top:.3rem;line-height:1.45}
.srow .sn b{color:var(--body)}
.tips{list-style:none;margin:.3rem 0 0;padding:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:.4rem 1.4rem}
.tips li{display:flex;gap:.8rem;align-items:flex-start;padding:.55rem 0}
.tips .tn{flex:0 0 1.7rem;height:1.7rem;border-radius:50%;background:#030712;color:#fff;font-weight:500;font-size:.85rem;display:flex;align-items:center;justify-content:center;margin-top:.1rem}
.tips b{color:var(--ink);font-size:.97rem}
.tips p{margin:.15rem 0 0;font-size:.9rem;line-height:1.55;color:var(--body)}
.cfgchip{display:inline-block;background:#F1EAFF;color:#030712;font-weight:500;font-size:.8rem;border-radius:999px;padding:.1rem .55rem;margin-right:.2rem}
@media (max-width:1100px){.kgrid,.pgrid,.sgrid{grid-template-columns:repeat(2,minmax(0,1fr))}.khero{grid-template-columns:1fr}}
@media (max-width:700px){.kgrid,.pgrid,.sgrid{grid-template-columns:1fr}}
.qwrap{display:flex;flex-direction:column;gap:1rem}
.qcard{background:#fff;border-radius:18px;box-shadow:var(--sh);padding:1rem 1.2rem 1.1rem}
.qh{display:flex;align-items:center;justify-content:space-between;margin-bottom:.55rem}
.qh b{font-size:1.15rem;font-weight:500;color:var(--ink);margin-right:.7rem}
.qh span{font-size:.9rem;color:var(--muted);font-weight:500}
.qh em{font-style:normal;font-size:.8rem;font-weight:500;color:var(--act);background:#F1EAFF;border-radius:999px;padding:.2rem .7rem}
.qr{display:grid;grid-template-columns:1.2fr 1.25fr 1.05fr 1.05fr .85fr 1.05fr .65fr;gap:.8rem;align-items:center;padding:.62rem .75rem;border-radius:12px;font-size:.93rem;color:var(--body)}
.qr+.qr{margin-top:.2rem}
.qhd{font-size:.76rem;font-weight:500;color:var(--muted);padding-top:.1rem;padding-bottom:.35rem;border-bottom:1px solid var(--line);border-radius:0;margin-bottom:.3rem}
.qr.base{background:#F8F5F1}
.qr.win{background:linear-gradient(90deg,#F1EAFF,#F1EAFF);}
.qm{display:flex;align-items:center;gap:.6rem}
.qm b{color:var(--ink);font-weight:500;display:block}
.qm small,.qs small{display:block;font-size:.76rem;color:var(--muted);font-weight:500}
.qdot{width:11px;height:11px;border-radius:50%;flex:none}
.qwin{font-style:normal;display:inline-block;margin-left:.45rem;font-size:.72rem;font-weight:500;color:#fff;background:var(--act);border-radius:999px;padding:.1rem .55rem;white-space:nowrap;vertical-align:middle}
.qv b{color:var(--ink);font-weight:500}
.sdv{font-size:.74rem;color:#6B7280;font-weight:500;margin-left:.1rem}
.qv i{display:block;height:6px;border-radius:99px;background:#EFEAE3;margin-top:.3rem;overflow:hidden}
.qv u{display:block;height:100%;border-radius:99px;text-decoration:none}
.qs b{color:var(--ink);font-weight:500}
@media (max-width:900px){.qr{grid-template-columns:1.2fr 1fr 1fr;row-gap:.5rem}.qhd{display:none}}
/* ── Judul section + subjudul: lebih lega dan proporsional ── */
.sec-h{margin:2.2rem 0 1.35rem!important}
.sec-h h2{font-size:1.55rem!important;line-height:1.25}
.sec-h p{font-size:1.1rem!important;color:#4B5563!important;font-weight:500;margin:.5rem 0 0!important;line-height:1.6!important;max-width:900px}
.rt-d{min-height:4.6rem!important;font-size:.98rem!important;color:var(--body)!important}
.rt-t{font-size:1.1rem!important}
.qwrap{margin-bottom:1.1rem}
.qcard{padding:1.1rem 1.3rem 1.2rem}
div[data-testid="stColumn"]:has(.card[style*="height:100%"]){align-self:stretch}
div[data-testid="stColumn"]:has(.card[style*="height:100%"]) [data-testid="stMarkdownContainer"],div[data-testid="stColumn"]:has(.card[style*="height:100%"]) [data-testid="stElementContainer"]{height:100%}
/* ── Feature Guide ── */
.fgintro{border-radius:20px;background:linear-gradient(165deg,color-mix(in srgb,var(--c) 9%,#fff) 0%,#fff 62%);box-shadow:var(--sh),inset 0 0 0 1px color-mix(in srgb,var(--c) 14%,transparent);padding:1.1rem 1.3rem;margin-bottom:1rem}
.fgintro p{font-size:1rem;line-height:1.7;color:var(--body);margin:.2rem 0 .4rem}
.fgd{display:grid;gap:.85rem;margin-bottom:1rem}
.fgd.two{grid-template-columns:repeat(2,minmax(0,1fr))}
.fgd.three{grid-template-columns:repeat(3,minmax(0,1fr))}
.fgc{background:#fff;border-radius:18px;box-shadow:var(--sh);padding:.95rem 1.05rem 1rem;transition:transform .2s,box-shadow .2s}
.fgc:hover{transform:translateY(-2px);box-shadow:0 12px 28px rgba(3,7,18,.11)}
.fgh{display:flex;align-items:center;gap:.6rem;margin-bottom:.35rem}
.fgh b{font-size:1.04rem;font-weight:500;color:var(--ink)}
.fgn{min-width:30px;height:30px;border-radius:10px;display:inline-grid;place-items:center;background:var(--c);color:#fff;font-size:.82rem;font-weight:500;flex:none}
.fgstar{margin-left:auto;font-size:.72rem;font-weight:500;color:#B45309;background:#FFF1CD;border-radius:999px;padding:.12rem .55rem;white-space:nowrap}
.fgc p{font-size:.93rem;color:var(--body);line-height:1.55;margin:.1rem 0 .3rem}
.fgan{font-size:.86rem;color:var(--muted);font-style:italic;margin-bottom:.55rem}
.fgrows{display:flex;flex-direction:column;gap:.32rem;margin-top:.3rem}
.fgr{display:grid;grid-template-columns:3.6rem 1fr 2.4rem 4.9rem;align-items:center;gap:.55rem;font-size:.84rem}
.fgl{color:var(--muted);font-weight:500}
.fgbar{height:8px;border-radius:99px;background:#EFEAE3;overflow:hidden}
.fgbar i{display:block;height:100%;border-radius:99px}
.fgv{color:var(--ink);font-weight:500;text-align:right}
.fgchip{justify-self:end;text-align:center;font-size:.72rem;font-weight:500;color:var(--c);background:color-mix(in srgb,var(--c) 13%,#fff);border-radius:999px;padding:.08rem .5rem;white-space:nowrap}
.fgc.slim .fgrows{margin-top:.1rem}
.fghow{background:#F1EAFF;border-radius:14px;padding:.75rem 1rem;font-size:.9rem;color:var(--body);line-height:1.65;margin-top:.2rem}
@media (max-width:1100px){.fgd.three{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:760px){.fgd.two,.fgd.three{grid-template-columns:1fr}}
.kpis{grid-template-columns:repeat(auto-fit,minmax(118px,1fr))!important}
.kpis.k6{grid-template-columns:repeat(6,minmax(0,1fr))!important;gap:.55rem!important}
.kpis.k6 .kpi{padding:.7rem .75rem!important}
.kpis.k6 .kpi-top{font-size:.8rem!important;gap:.4rem!important;line-height:1.15}
.kpis.k6 .kpi-top .ic{width:26px!important;height:26px!important;flex:0 0 26px}
.kpis.k6 .kpi-top .ic svg{width:14px;height:14px}
.kpis.k6 .kpi-v{font-size:1.35rem!important;margin:.35rem 0 .1rem!important;white-space:nowrap}
.kpis.k6 .kpi-s{font-size:.76rem!important;line-height:1.35}
.kpi-top{white-space:normal}
.fcwrap.wide{overflow-x:auto}
/* ── Why Select Features ── */
.why-hero{display:flex;gap:1rem;align-items:flex-start;border-radius:20px;background:linear-gradient(165deg,color-mix(in srgb,var(--c) 9%,#fff) 0%,#fff 62%);box-shadow:var(--sh),inset 0 0 0 1px color-mix(in srgb,var(--c) 14%,transparent);padding:1.1rem 1.3rem;margin-bottom:1rem}
.why-ic{width:42px;height:42px;border-radius:14px;background:color-mix(in srgb,var(--c) 14%,#fff);color:var(--c);display:grid;place-items:center;flex:none}
.why-ic svg{width:22px;height:22px}
.why-t{font-size:1.12rem;font-weight:500;color:var(--ink);margin-bottom:.15rem}
.why-hero p{font-size:1rem;line-height:1.65;color:var(--body);margin:.1rem 0 0}
.why-fun{background:#fff;border-radius:20px;box-shadow:var(--sh);padding:1.1rem 1.3rem 1.2rem;margin-bottom:1rem}
.why-st{margin-top:.85rem}
.why-sh{display:flex;align-items:baseline;gap:.6rem;font-size:.95rem;font-weight:500;color:var(--body)}
.why-sh b{font-size:1.45rem;font-weight:500;color:var(--ink);margin-left:auto}
.why-pct{font-size:.78rem;font-weight:500;color:#2F6B12;background:#E3F7D6;border-radius:999px;padding:.1rem .55rem}
.why-bar{height:14px;border-radius:99px;background:#EFEAE3;overflow:hidden;margin:.3rem 0 .2rem}
.why-bar i{display:block;height:100%;border-radius:99px;min-width:6px}
.why-st small{font-size:.8rem;color:var(--muted);font-weight:500}
.why-micc{background:linear-gradient(135deg,#F1EAFF,#F1EAFF);border-radius:20px;padding:1.1rem 1.3rem;margin-bottom:1rem}
.why-mh{font-size:1rem;color:var(--body);margin-bottom:.7rem}
.why-mh b{color:var(--ink);font-size:1.08rem}
.why-eq{display:flex;flex-wrap:wrap;align-items:center;gap:.5rem;margin-bottom:.8rem}
.why-eq span{font-weight:500;font-size:.95rem;border-radius:12px;padding:.4rem .8rem}
.eq-a{background:#F1EAFF;color:#5B3FB0}.eq-b{background:#EAF8FC;color:#1F6F85}.eq-c{background:#030712;color:#fff}
.eq-o{font-size:1.2rem!important;color:var(--muted);padding:0!important}
.why-two{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem}
.why-two>div{background:#fff;border-radius:14px;padding:.7rem .9rem;box-shadow:0 1px 0 rgba(3,7,18,.04)}
.why-two b{color:var(--ink);font-size:.95rem}
.why-two p{font-size:.88rem;color:var(--body);line-height:1.55;margin:.15rem 0 0}
@media (max-width:760px){.why-two{grid-template-columns:1fr}}
/* ── Kartu hasil per metode (Results) ── */
div[data-testid="stColumn"]:has(.vcard){align-self:stretch}
div[data-testid="stColumn"]:has(.vcard) [data-testid="stElementContainer"],div[data-testid="stColumn"]:has(.vcard) [data-testid="stMarkdownContainer"]{height:100%}
.vcard{border-radius:20px;background:linear-gradient(165deg,color-mix(in srgb,var(--c) 9%,#fff) 0%,#fff 62%);box-shadow:var(--sh),inset 0 0 0 1px color-mix(in srgb,var(--c) 14%,transparent);padding:1rem 1.1rem 1.05rem;height:100%;display:flex;flex-direction:column;margin-bottom:1rem}
.vcard.win{box-shadow:0 12px 30px rgba(3,7,18,.16)}
.vh{display:flex;align-items:center;gap:.55rem;margin-bottom:.45rem}
.vh b{font-size:1.15rem;font-weight:500}
.vdot{width:12px;height:12px;border-radius:50%;background:var(--c);flex:none}
.vcrown{margin-left:auto;font-size:.72rem;font-weight:500;color:#fff;background:linear-gradient(135deg,#030712,#6B7280);border-radius:999px;padding:.15rem .6rem}
.vchips{display:flex;flex-wrap:wrap;gap:.35rem;margin-bottom:.8rem}
.vchips span{font-size:.76rem;font-weight:500;color:var(--muted);background:#F8F5F1;border-radius:999px;padding:.12rem .55rem}
.vgrid{display:grid;grid-template-columns:1fr 1fr;gap:.55rem}
.vt{background:color-mix(in srgb,var(--c) 7%,#fff);border-radius:14px;padding:.6rem .75rem}
.vt small{display:block;font-size:.76rem;font-weight:500;color:var(--muted)}
.vt b{display:block;font-size:1.3rem;font-weight:500;color:var(--ink);font-variant-numeric:tabular-nums;margin-top:.1rem}
.vbadges{display:flex;flex-wrap:wrap;gap:.35rem;margin-top:.8rem;min-height:3.6rem;align-content:flex-start}
.vbadge{font-size:.76rem;font-weight:500;color:var(--c);background:color-mix(in srgb,var(--c) 12%,#fff);border-radius:999px;padding:.18rem .6rem;white-space:nowrap}
/* KPI Results: label dan ikon sejajar */
.kpi-top{min-height:2.6rem;font-size:.9rem!important;line-height:1.25}
.kpi-top .ic{flex:none;width:32px!important;height:32px!important}
/* ── Dropdown / multiselect: popover lebih halus ── */
@keyframes ddin{from{opacity:0;transform:translateY(-6px) scale(.985)}to{opacity:1;transform:none}}
div[data-baseweb="popover"]{z-index:99999}
div[data-baseweb="popover"]>div{background:#fff!important;border-radius:16px!important;border:1px solid #E5E7EB!important;
  box-shadow:0 22px 48px rgba(3,7,18,.20),0 2px 6px rgba(3,7,18,.06)!important;overflow:hidden;animation:ddin .16s ease-out;transform-origin:top center}
div[data-baseweb="popover"] ul{background:#fff!important;padding:.4rem!important;max-height:300px!important;overflow-y:auto}
div[data-baseweb="popover"] li{background:transparent!important;border-radius:11px!important;margin:1px 0!important;padding:.55rem .85rem!important;font-size:.95rem!important;font-weight:500!important;color:var(--body)!important;
  transition:background .12s,color .12s;cursor:pointer}
div[data-baseweb="popover"] li:hover,div[data-baseweb="popover"] li[data-highlighted="true"],div[data-baseweb="popover"] li:focus{background:#F1EAFF!important;color:var(--act)!important}
div[data-baseweb="popover"] li[aria-selected="true"]{background:#E5D6FF!important;color:var(--act)!important;font-weight:500!important}
div[data-baseweb="popover"] li[aria-selected="true"]::after{content:"✓";float:right;font-weight:500}
div[data-baseweb="popover"] li *{color:inherit!important;font-size:inherit!important;font-weight:inherit!important}
div[data-baseweb="popover"] ul::-webkit-scrollbar{width:8px}
div[data-baseweb="popover"] ul::-webkit-scrollbar-thumb{background:#D1D5DB;border-radius:99px}
/* kotak multiselect + tag */
div[data-baseweb="select"]>div{transition:box-shadow .15s}
div[data-baseweb="select"]:focus-within>div{box-shadow:inset 0 0 0 1.5px var(--act),0 0 0 4px rgba(3,7,18,.12)!important}
span[data-baseweb="tag"]{border-radius:999px!important;background:var(--act)!important;padding:.1rem .2rem .1rem .65rem!important;font-weight:500!important;transition:filter .12s}
span[data-baseweb="tag"]:hover{filter:brightness(1.08)}
[data-testid="stMultiSelect"] [data-baseweb="select"]>div{padding:.25rem .35rem!important;min-height:2.7rem}

/* ── Tooltip nama fitur pada kotak bit ── */
[data-tip]{position:relative}
[data-tip]:hover{z-index:30}
[data-tip]::after{content:attr(data-tip);position:absolute;left:50%;bottom:calc(100% + 9px);transform:translate(-50%,4px);white-space:pre;text-align:center;
  background:#030712;color:#fff;font-family:var(--ui);font-size:.82rem;font-weight:500;line-height:1.45;padding:.45rem .75rem;border-radius:11px;
  box-shadow:0 10px 24px rgba(3,7,18,.28);opacity:0;pointer-events:none;transition:opacity .12s,transform .12s;z-index:40}
[data-tip]::before{content:"";position:absolute;left:50%;bottom:calc(100% + 3px);transform:translate(-50%,4px);border:6px solid transparent;border-top-color:#030712;border-bottom:0;
  opacity:0;pointer-events:none;transition:opacity .12s,transform .12s;z-index:40}
[data-tip]:hover::after,[data-tip]:hover::before{opacity:1;transform:translate(-50%,0)}
.hero-bits-wrap,.hero-bits-grid,.card:has(.hero-bits-grid){overflow:visible!important}

/* chip konteks di atas kartu: sejajar dengan panel kiri dan lebih lega ke kartu */
.chips{margin:0 0 .9rem!important}
/* ── Penjelasan crossover / mutasi dengan angka acak ── */
.xcard{margin-top:.9rem}
.xsteps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.7rem;margin:.2rem 0 .9rem}
.xs{display:flex;gap:.65rem;background:#F1EAFF;border-radius:14px;padding:.7rem .85rem}
.xs>span{flex:none;width:26px;height:26px;border-radius:50%;background:var(--act);color:#fff;font-weight:500;font-size:.82rem;display:grid;place-items:center}
.xs b{font-size:.92rem;color:var(--ink)}
.xs p{font-size:.88rem;line-height:1.55;color:var(--body);margin:.15rem 0 0}
.nt-wrap{overflow-x:auto;padding:.2rem 0 .4rem}
.nt{display:flex;flex-direction:column;gap:4px;min-width:calc(var(--lw) + var(--n) * 2.6rem)}
.nt-r{display:grid;grid-template-columns:var(--lw) repeat(var(--n),minmax(2.3rem,1fr));gap:4px;align-items:center}
.nt-l{font-size:.8rem;font-weight:500;color:var(--muted);padding-right:.4rem}
.nt-c{text-align:center;font-family:var(--mono);font-size:.8rem;font-weight:500;border-radius:9px;padding:.32rem 0;background:#F8F5F1;color:#4B5563}
.nt-h{background:none;color:var(--muted);font-size:.72rem;font-weight:500}
.nt-c.p1{background:#F1EAFF;color:#171717}.nt-c.p2{background:#EAF8FC;color:#1F6F85}
.nt-c.r{background:#fff;box-shadow:inset 0 0 0 1px #E5E7EB;color:#030712}
.nt-c.r.lo{background:#FFF1CD;box-shadow:inset 0 0 0 1.5px #B8860B;color:#8A5A00}
.nt-c.yes{background:#F1EAFF;color:#5B3FB0;font-family:var(--ui);font-size:.74rem}
.nt-c.no{background:none;color:#9CA3AF;font-family:var(--ui);font-size:.72rem;font-weight:500}
.xnote{background:#FFF1CD;border-radius:12px;padding:.6rem .85rem;font-size:.92rem;color:#5C4A12;line-height:1.6;margin-top:.5rem}
.xfoot{font-size:.8rem;color:var(--muted);margin-top:.6rem;line-height:1.55}
@media (max-width:1000px){.xsteps{grid-template-columns:1fr}}
.obit.rn{font-size:.66rem;font-weight:500;background:#F8F5F1;border:1.5px dashed #D5D9E6;color:#6B7280;letter-spacing:-.02em}
.obit.rn.lo{background:#FFF1CD;border:1.5px solid #B8860B;color:#8A5A00}
.dpwrap{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:.9rem;margin-top:.6rem}
.dpc{background:linear-gradient(165deg,color-mix(in srgb,var(--c) 8%,#fff),#fff 70%);border-radius:18px;padding:1rem 1.05rem;box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--c) 14%,transparent)}
.dph{display:grid;grid-template-columns:auto 1fr;align-items:center;gap:.4rem .5rem;margin-bottom:.8rem}
.dph i{width:11px;height:11px;border-radius:50%;background:var(--c);flex:none}
.dph h4{margin:0;font-size:1.08rem;font-weight:500;color:var(--ink)}
.dph em{font-style:normal;font-size:.74rem;font-weight:500;color:var(--c);background:color-mix(in srgb,var(--c) 11%,#fff);border-radius:99px;padding:.15rem .6rem;grid-column:1/-1;justify-self:start}
.dpg{display:grid;grid-template-columns:1fr 1fr;gap:.5rem}
.dpt{background:#fff;border-radius:12px;padding:.55rem .7rem;box-shadow:inset 0 0 0 1px #EFEAE3;display:flex;flex-direction:column;gap:.1rem}
.dpt b{font-size:1.22rem;font-weight:500;color:var(--ink);font-variant-numeric:tabular-nums;line-height:1.2}
.dpt span{font-size:.76rem;font-weight:500;color:var(--muted)}
.dpc p{margin:.75rem 0 0!important;font-size:.88rem!important;color:#4B5563;line-height:1.5!important}
.op-row{gap:.6rem}
.op-lbl{width:clamp(70px,11%,120px)}
.op-strip{display:flex;flex:1 1 0;min-width:0;gap:4px}
.obit{flex:1 1 0;min-width:0;width:auto;max-width:36px}
.obit.rn{font-size:clamp(.5rem,1.1vw,.66rem)}
@media(max-width:760px){.hero-bits-wrap{overflow-x:auto!important}.op-row{min-width:560px}}
.mcard{background:linear-gradient(165deg,color-mix(in srgb,var(--c) 8%,#fff),#fff 60%);box-shadow:var(--sh),inset 0 0 0 1px color-mix(in srgb,var(--c) 14%,transparent);padding:1.15rem 1.2rem;display:flex;flex-direction:column}
.mcard h4{font-size:1.12rem;margin-bottom:.15rem}
.mcard .tg{margin-bottom:.8rem}
.mcard .analogy{background:#fff!important;border:0!important;border-radius:14px!important;box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--c) 18%,transparent);padding:.7rem .85rem!important;font-size:.88rem;line-height:1.55}
.mcard ul{list-style:none;margin:.9rem 0 0;padding:0;counter-reset:ms;display:flex;flex-direction:column;gap:.5rem}
.mcard li{counter-increment:ms;display:flex;gap:.65rem;align-items:flex-start;margin:0;font-size:.9rem;line-height:1.5}
.mcard li::before{content:counter(ms);flex:none;width:22px;height:22px;border-radius:50%;background:color-mix(in srgb,var(--c) 14%,#fff);color:var(--c);font-size:.72rem;font-weight:500;display:flex;align-items:center;justify-content:center;margin-top:1px}
.mcard li{display:block!important;position:relative;padding-left:1.9rem;min-height:22px}
.mcard li::before{position:absolute;left:0;top:1px;margin:0!important}
.obit{border-radius:9px;font-size:clamp(.7rem,1.3vw,.95rem)}
.obit .oi{font-size:clamp(.42rem,.8vw,.55rem)}
.obit{height:auto;aspect-ratio:34/38;min-height:26px}
.obit.rn{letter-spacing:-.04em}
div[data-testid="stColumn"]:has(.mcard){align-self:stretch}
div[data-testid="stColumn"]:has(.mcard) [data-testid="stElementContainer"],div[data-testid="stColumn"]:has(.mcard) [data-testid="stMarkdownContainer"]{height:100%}
.mcard .tg{min-height:2.6rem}
.mcard .analogy{min-height:5.6rem}
/* bit grids: selalu di dalam kartu, scroll horizontal kalau sempit */
.hero-bits-wrap{overflow-x:auto!important;overflow-y:visible;max-width:100%;box-sizing:border-box}
.op-row{min-width:max-content}
.op-lbl{width:104px!important;flex:none}
.op-strip{flex:none!important}
.obit{flex:none!important;width:34px!important;max-width:none!important}
.obit.rn{font-size:.62rem}
@media(max-width:1180px){
div[data-testid="stHorizontalBlock"]:has(.st-key-repl_rail){flex-direction:column!important;gap:1rem!important}
div[data-testid="stHorizontalBlock"]:has(.st-key-repl_rail)>div[data-testid="stColumn"]{width:100%!important;flex:1 1 auto!important;min-width:0!important}
}
div[data-testid="stColumn"]:has(.mcard)>div[data-testid="stVerticalBlock"]{height:100%}
div[data-testid="stColumn"]:has(.mcard) [data-testid="stMarkdownContainer"]>*{height:100%}
div[data-testid="stColumn"]:has(.mcard) .mcard{height:100%;box-sizing:border-box}
div[data-testid="stColumn"] :has(.mcard){height:100%}
.mcard{padding-bottom:1.6rem!important}
/* Experiment Settings: jarak lebih lega dan proporsional */
div[class*="st-key-picker"]{padding:1.25rem 1.3rem 1.35rem!important}
div[class*="st-key-picker"]>div[data-testid="stVerticalBlock"]{gap:.7rem}
div[class*="st-key-picker"] .pk-h{margin:1.15rem 0 .35rem!important;gap:.6rem}
div[class*="st-key-picker"] .pk-h:first-child{margin-top:.3rem!important}
div[class*="st-key-picker"] .pk-t{font-size:.95rem}
div[class*="st-key-picker"] .pk-n{width:24px;height:24px}
div[class*="st-key-picker"] .pk-sub{margin:1.3rem 0 .4rem!important;padding-top:1.1rem!important}
div[class*="st-key-picker"] .pk-pl{margin:.9rem 0 .3rem!important}
div[class*="st-key-picker"] [data-testid="stWidgetLabel"]{margin-bottom:.45rem!important;min-height:0}
div[class*="st-key-picker"] [data-testid="stButtonGroup"]{gap:.5rem!important;flex-wrap:wrap}
div[class*="st-key-picker"] [data-testid="stButtonGroup"]>div{gap:.5rem!important;row-gap:.55rem!important;flex-wrap:wrap}
div[class*="st-key-picker"] .pk-sum{padding:1rem 1.15rem!important;margin-top:1.3rem!important;line-height:1.7!important}
div[class*="st-key-picker"] hr{margin:1.1rem 0!important}
div[class*="st-key-picker"] [data-testid="stHorizontalBlock"]{align-items:center!important;margin-bottom:.3rem}
div[class*="st-key-picker"] [data-testid="stHorizontalBlock"] button{min-height:2.3rem}
.rtw{overflow:auto;border-radius:12px;box-shadow:inset 0 0 0 1px #EFEAE3;margin-top:.6rem;scrollbar-width:thin}
.rtb{width:100%;border-collapse:collapse;font-size:.8rem;font-variant-numeric:tabular-nums;white-space:nowrap}
.rtb th{position:sticky;top:0;background:#F8F5F1;color:#4B5563;font-weight:500;text-align:right;padding:.5rem .7rem;font-size:.74rem;z-index:1}
.rtb td{text-align:right;padding:.38rem .7rem;border-top:1px solid #F0F2F8;color:#030712}
.rtb th:first-child,.rtb td:first-child{text-align:left;font-weight:500}
.rtb th:last-child,.rtb td:last-child{text-align:left}
.rtb tr.cur td{background:#F1EAFF;font-weight:500}
.rtb .ok{color:#0E8F6B;font-weight:500}.rtb .wr{color:#B7791F;font-weight:500}.rtb .bd{color:#D63B5A;font-weight:500}.rtb .mu{color:#6B7280}
.rtn{margin:.6rem 0 0!important;font-size:.8rem!important;color:#6B7280;line-height:1.5!important}
/* Three Methods: lebih compact */
.mcard{padding:.95rem 1.05rem 1.05rem!important}
.mcard .tg{min-height:0!important;margin-bottom:.55rem!important;font-size:.9rem}
.mcard .analogy{min-height:0!important;padding:.7rem .85rem!important;font-size:.85rem;line-height:1.5}
.mcard ul{margin:.65rem 0 0!important;gap:.3rem!important}
.mcard li{font-size:.88rem!important;line-height:1.45!important;min-height:0!important}
.mc2{background:#fff;border-radius:22px;padding:1.15rem 1.15rem 1.2rem;box-shadow:var(--sh);height:100%;box-sizing:border-box;display:flex;flex-direction:column;gap:.85rem}
.mc2h{display:flex;align-items:center;gap:.75rem}
.mc2i{flex:none;min-width:44px;height:44px;padding:0 .5rem;border-radius:14px;display:grid;place-items:center;background:color-mix(in srgb,var(--c) 14%,#fff);color:var(--t);font-weight:500;font-size:.82rem;letter-spacing:.02em}
.mc2h h4{margin:0;font-size:1.08rem;font-weight:500;color:var(--ink);line-height:1.25}
.mc2h p{margin:.1rem 0 0!important;font-size:.86rem!important;color:var(--muted);line-height:1.35!important}
.mc2q{background:color-mix(in srgb,var(--c) 8%,#fff);border-radius:14px;padding:.7rem .9rem;font-size:.88rem;line-height:1.5;color:#4B5563}
.mc2q em{display:block;font-style:normal;font-size:.68rem;font-weight:500;letter-spacing:.08em;text-transform:uppercase;color:var(--t);margin-bottom:.15rem}
.mc2l{font-size:.68rem;font-weight:500;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin-top:.1rem}
.mc2g{display:grid;grid-template-columns:1fr 1fr;gap:.5rem;flex:1;align-content:stretch;grid-auto-rows:1fr}
.mc2t{border-radius:12px;padding:.6rem .75rem;box-shadow:inset 0 0 0 1px #E9ECF5;display:flex;flex-direction:column;gap:.15rem;background:#FBFBFE}
.mc2t.w2{grid-column:1/-1}
.mc2t b{font-size:.9rem;font-weight:500;color:var(--ink);line-height:1.3}
.mc2t span{font-size:.82rem;color:#4B5563;line-height:1.42}
@media(max-width:1100px){.mc2g{grid-template-columns:1fr}.mc2t.w2{grid-column:auto}}
div[data-testid="stColumn"]:has(.mc2)>div[data-testid="stVerticalBlock"]{height:100%}
div[data-testid="stColumn"] :has(.mc2){height:100%}
.mc2h h4{margin:0!important;padding:0!important;line-height:1.25!important}
.mc2h>div{display:flex;flex-direction:column;gap:.15rem;min-width:0}
.mc2h p{margin:0!important}
.mc2g{grid-auto-rows:auto!important;align-content:stretch!important}
.mc2q{min-height:5.1rem}
.mc2{height:auto!important;min-height:100%}
.mc2{height:auto!important;min-height:0}
.mc2q{min-height:5.6rem}
.mc2g{grid-auto-rows:auto!important;align-content:start!important}
.mc2t{min-height:4.7rem}
.mc2t.w2{min-height:3.4rem}
.mc2h>div p{min-height:2.4em}
.mc2q{min-height:4.9rem}
.mc2{min-height:29.8rem}
.mc2g{display:flex!important;flex-direction:column;gap:.55rem!important;grid-template-columns:none!important}
.mc2s{display:flex;gap:.65rem;align-items:flex-start;font-size:.88rem;line-height:1.5;color:#4B5563}
.mc2s i{flex:none;width:1.45rem;height:1.45rem;border-radius:50%;background:color-mix(in srgb,var(--c) 14%,#fff);color:var(--t);font-style:normal;font-weight:500;font-size:.74rem;display:grid;place-items:center;margin-top:.05rem}
.mc2s b{color:var(--ink);font-weight:500}
.mc2{min-height:27.4rem}
div[data-testid="stHorizontalBlock"]:has(.mc2){margin-bottom:1.8rem}
@media(max-width:1180px){
div[data-testid="stHorizontalBlock"]:has(div[class*="st-key-picker"]){flex-direction:column!important;gap:1rem!important}
div[data-testid="stHorizontalBlock"]:has(div[class*="st-key-picker"])>div[data-testid="stColumn"]{width:100%!important;flex:1 1 auto!important;min-width:0!important;position:static!important;max-height:none!important;overflow:visible!important;align-self:stretch!important}
}
.meaning{display:flex;gap:.7rem;align-items:flex-start;background:#fff;border-radius:14px;padding:.7rem 1rem;box-shadow:inset 0 0 0 1px #E5E7EB;margin:.2rem 0 1rem;font-size:.9rem;line-height:1.55;color:#4B5563}
.meaning b{flex:none;font-size:.68rem;letter-spacing:.08em;text-transform:uppercase;color:var(--act);background:#F1EAFF;border-radius:99px;padding:.22rem .65rem;margin-top:.1rem}
.ans-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:.9rem;margin-bottom:.8rem}
.ans-t{background:#fff;border-radius:18px;padding:1rem 1.15rem 1.1rem;box-shadow:var(--sh);display:flex;flex-direction:column;gap:.15rem}
.ans-t small{font-size:.72rem;font-weight:500;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
.ans-t b{font-size:1.7rem;font-weight:500;color:var(--ink);line-height:1.2}
.ans-t p{margin:.2rem 0 0!important;font-size:.88rem!important;line-height:1.5!important;color:#4B5563}
.gls-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem;counter-reset:gls}
.gls-t{counter-increment:gls;background:#E3F7D6;border-radius:var(--r);padding:1.5rem;box-shadow:none;display:flex;flex-direction:column;gap:.6rem;min-width:0;min-height:190px}
.gls-t:nth-child(3n+2){background:#FFF1CD}
.gls-t:nth-child(3n+3){background:#DDF5FB}
.gls-t::before{content:counter(gls,decimal-leading-zero);align-self:flex-start;font-size:.78rem;font-weight:500;color:var(--ink);background:#fff;border-radius:999px;padding:.15rem .7rem;letter-spacing:.02em}
.gls-t b{font-size:1.3rem;line-height:1.15;letter-spacing:-.02em;font-weight:500;color:var(--ink)}
.gls-t span{font-size:.95rem;line-height:1.45;color:#030712}
@media(max-width:980px){.gls-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.gls-t:nth-child(n){min-height:0}.gls-t:nth-child(4n+2),.gls-t:nth-child(4n+3){background:#FFF1CD}.gls-t:nth-child(4n+1),.gls-t:nth-child(4n){background:#E3F7D6}.gls-t:nth-child(5n){background:#DDF5FB}}
@media(max-width:640px){.gls-grid{grid-template-columns:1fr}.gls-t:nth-child(n){padding:1.2rem}}
.eq-row{display:flex;flex-wrap:wrap;align-items:center;gap:.5rem .55rem}
.eq-row i{font-style:normal;font-weight:500;color:var(--muted)}
.eq-c{display:inline-flex;flex-direction:column;background:#F8F5F1;border-radius:12px;padding:.45rem .8rem;font-size:.76rem;font-weight:500;color:#4B5563;line-height:1.3}
.eq-c b{font-size:1.15rem;font-weight:500;color:var(--ink)}
.eq-c.tot{background:var(--act);color:#DDE2FF}.eq-c.tot b{color:#fff}
.why3{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:.8rem;margin-top:.5rem}
.why3>div{display:flex;gap:.6rem;align-items:flex-start}
.why3>div>b{flex:none;width:1.5rem;height:1.5rem;border-radius:50%;background:#F1EAFF;color:var(--act);display:grid;place-items:center;font-size:.78rem;font-weight:500}
.why3 p{margin:0!important;font-size:.88rem!important;line-height:1.5!important}
.why-ex{margin:.8rem 0 0!important;background:#F8F5F1;border-radius:12px;padding:.65rem .9rem;font-size:.88rem!important;line-height:1.55!important}
div[class*="st-key-picker"]{padding:1rem 1.05rem 1.1rem!important}
div[class*="st-key-picker"]>div[data-testid="stVerticalBlock"]{gap:.5rem}
div[class*="st-key-picker"] .pk-h{margin:.85rem 0 .3rem!important}
div[class*="st-key-picker"] .pk-sub{margin:.9rem 0 .25rem!important;padding-top:.75rem!important}
div[class*="st-key-picker"] .pk-pl{margin:.65rem 0 .25rem!important}
div[class*="st-key-picker"] [data-testid="stWidgetLabel"]{margin-bottom:.3rem!important}
div[class*="st-key-picker"] .pk-sum{padding:.8rem .95rem!important;margin-top:.9rem!important;line-height:1.6!important}
div[class*="st-key-picker"] hr{margin:.8rem 0!important}
.pk-hint{font-size:.8rem;line-height:1.45;color:var(--muted);margin:.1rem 0 .2rem}
.pk-hint b{color:var(--ink)}
.op-lbl small{display:block;font-size:.62rem;font-weight:500;opacity:.7;letter-spacing:.02em}
.howto{display:flex;flex-wrap:wrap;gap:.6rem;margin:.2rem 0 1rem}
.howto>div{flex:1 1 200px;display:flex;align-items:center;gap:.6rem;background:#fff;border-radius:14px;padding:.6rem .85rem;box-shadow:inset 0 0 0 1px #E5E7EB;font-size:.86rem;color:#4B5563}
.howto b{flex:none;width:1.5rem;height:1.5rem;border-radius:50%;background:#F1EAFF;color:var(--act);display:grid;place-items:center;font-size:.78rem;font-weight:500}
.sec-h h2{margin:0!important;padding:0!important}
.sec-h p{margin:.2rem 0 0!important}
.sec-h{margin:2rem 0 1rem!important}
.fgtot{display:inline-block;font-size:.92rem;font-weight:500;color:var(--ink);background:color-mix(in srgb,var(--c) 14%,#fff);border-radius:999px;padding:.25rem .85rem;margin:.2rem 0 .5rem}
.fgfs{display:flex;flex-wrap:wrap;gap:.4rem;margin-top:.35rem}
.fgf{display:inline-flex;align-items:center;gap:.4rem;font-size:.84rem;font-weight:500;color:var(--ink);background:#F8F5F1;border-radius:10px;padding:.28rem .65rem}
.fgf i{font-style:normal;font-weight:500;color:var(--muted)}
.why-eq{margin:1.1rem 0 .9rem!important}
.howto{margin-bottom:1rem}
.fml{font-family:"JetBrains Mono","SF Mono",Menlo,Consolas,monospace;font-size:.86rem;line-height:1.5;color:var(--ink);background:#F8F5F1;border-radius:12px;padding:.6rem .85rem;margin-top:.5rem;overflow-x:auto}
.fml.big{font-size:.98rem;font-weight:500;text-align:center;padding:.8rem 1rem;margin:.9rem 0;background:linear-gradient(135deg,#F1EAFF,#F1EAFF)}
.fml.big span{display:block;font-family:inherit;font-size:.8rem;font-weight:500;color:var(--muted);margin-top:.15rem}
.stl{display:flex;flex-direction:column;gap:.55rem;margin-top:.35rem}
.stl>div{display:flex;gap:.7rem;align-items:flex-start}
.stl>div>i{flex:none;width:1.55rem;height:1.55rem;border-radius:50%;background:#F1EAFF;color:var(--act);display:grid;place-items:center;font-size:.8rem;font-weight:500;font-style:normal;margin-top:.05rem}
.stl p{margin:0!important;font-size:.93rem!important;line-height:1.55!important}
.fml{font-size:.74rem;white-space:nowrap}
.fml.big{font-size:.98rem;white-space:normal}
/*RESKIN-BEGIN*/
/* ═══════════════════════════════════════════════════════════════════════
   RESKIN — mengikuti DESIGN.md ("Tedy"): canvas putih, wash pastel, satu aksen
   raspberry (#fd1774) hanya untuk tombol aksi utama. Hanya tampilan; tidak ada
   logika/isi yang berubah. Selector berbasis data-testid diberi komentar.
   ═══════════════════════════════════════════════════════════════════════ */
:root{
  /* token DESIGN.md */
  --color-raspberry-pulse:#fd1774; --color-ink-black:#030712; --color-lavender-mist:#e5d6ff;
  --color-mint-cream:#e3f7d6; --color-butter-cream:#fff1cd; --color-sky-wash:#ddf5fb; --color-sand-wash:#f4efe9;
  --color-carbon:#171717; --color-steel:#6b7280; --color-silver:#e5e7eb; --color-pure-white:#ffffff;
  --color-lime-zest:#64d71e; --color-teal-current:#4bb7cf;
  /* turunan (hanya untuk keterbacaan grafik/teks, lihat catatan keputusan) */
  --teal-deep:#2A8FA8; --lav-deep:#8E6BE0; --teal-text:#1F6F85; --lav-text:#5B3FB0;
  --sp-8:8px; --sp-16:16px; --sp-24:24px; --sp-32:32px; --sp-80:80px;
  /* alias token lama -> palet baru (CSS lama memakai nama ini) */
  --ink:#030712; --body:#030712; --muted:#4B5563; --mute:#6b7280; --line:#e5e7eb; --line2:#e5e7eb;
  --bg:var(--wash,#F4EEFF); --card:#fff;
  --act:#030712; --act-d:#171717; --navy:#171717; --primary:#030712; --primary-d:#171717; --primary-s:#F1EAFF;
  --lime:#E5D6FF; --lime-s:#F1EAFF; --lime-d:#4B2FA0;
  --ga:#030712; --sa:#2A8FA8; --hy:#8E6BE0; --pink:#2A8FA8; --teal:#8E6BE0; --rose:#2A8FA8;
  --ok:#2F6B12; --ok-s:#e3f7d6; --bad:#B45309; --bad-s:#fff1cd; --warn:#8A5A00; --warn-s:#fff1cd; --info-s:#ddf5fb;
  --ui:'Inter',ui-sans-serif,system-ui,-apple-system,'Segoe UI',Roboto,sans-serif; --mono:'Inter',ui-sans-serif,system-ui,sans-serif;
  --r:32px; --r-md:20px; --r-sm:16px;
  --sh:0 0 0 0 rgba(0,0,0,0);                      /* kartu datar: kontras warna, bukan bayangan */
  --sh-cta:rgba(253,23,116,.6) 0 14px 35px -18px;   /* bayangan khas tombol utama */
}
html{font-size:16px}
body{letter-spacing:-.005em}
.stApp{background:var(--wash,#F4EEFF)!important;font-feature-settings:normal}
b,strong{font-weight:500}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5{font-weight:500}
.stApp [data-testid="stMarkdownContainer"] p,.stApp [data-testid="stMarkdownContainer"] li{line-height:1.5;color:var(--ink)}
.small,.card .small{line-height:1.5}

/* Layout: lebar 1200px, padding sisi lega, jarak section 80px */
.block-container{max-width:1200px!important;padding:1.25rem 2rem 4rem!important}
[data-testid="stVerticalBlock"]{gap:1rem}
.sec-h{margin:5rem 0 1.5rem!important}
.sec-h h2{font-size:clamp(1.6rem,2.6vw,1.9rem)!important;line-height:1.05!important;letter-spacing:-.02em!important;font-weight:500!important}
.sec-h p{font-size:1.0625rem!important;line-height:1.45!important;color:var(--muted)!important;font-weight:400!important}
.sec-h .nm{background:var(--ink);color:#fff}
div[data-testid="stElementContainer"]:has(.sec-h:first-child){margin-top:0}
:focus-visible{outline:3px solid rgba(142,107,224,.55)!important;outline-offset:2px!important}

/* Sidebar: putih, item nav = pill; aktif = lavender + teks ink */
section[data-testid="stSidebar"]{background:#fff!important;box-shadow:none!important;border-right:1px solid var(--silver,#e5e7eb)!important}
.brand-mark{background:var(--color-lavender-mist);border-radius:16px}
.brand-mark i{background:rgba(3,7,18,.14)}
.brand-mark i.on{background:var(--ink)}
.brand-t{font-weight:500;letter-spacing:-.02em}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"]{border-radius:999px!important}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"]:hover{background:var(--color-sand-wash)}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"][data-selected="true"]{background:var(--color-lavender-mist)}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"][data-selected="true"] p{color:var(--ink)!important;font-weight:500!important}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"][data-selected="true"]::before{background-color:var(--ink)}
section[data-testid="stSidebar"] .st-key-nav label[data-testid="stRadioOption"] p{font-weight:500}
[data-testid="stExpandSidebarButton"],[data-testid="collapsedControl"]{box-shadow:none!important;border:1px solid var(--silver,#e5e7eb)!important;border-radius:999px!important}

/* Stepper = pill-nav putih */
.stepper{background:#fff;box-shadow:none;border-radius:999px;padding:.35rem .5rem;margin-bottom:1rem}
.stp.active{background:var(--ink)}
.stp.active .dot{background:var(--color-lavender-mist);color:var(--ink)}
.stp.active .tx{color:#fff}
.stp.done .dot{background:var(--color-mint-cream);color:var(--ok)}
.stp .dot{background:var(--color-sand-wash)}
.stp-line{background:var(--silver,#e5e7eb)}

/* Hero halaman = kartu lavender (menggantikan hero berfoto) */
.page-h{background:var(--color-lavender-mist);background-image:radial-gradient(60% 90% at 100% 0%,rgba(75,183,207,.30),transparent 65%),radial-gradient(55% 80% at 0% 100%,rgba(255,241,205,.85),transparent 60%);
  border-radius:var(--r);padding:clamp(1.5rem,4vw,3rem) clamp(1.5rem,4vw,3rem);margin:0 0 2rem}
.page-h .eyebrow{display:inline-block;background:#fff;color:var(--ink);font-size:.875rem;font-weight:500;padding:.5rem .9rem;border-radius:999px;border:1px solid rgba(3,7,18,.08);margin-bottom:1.1rem}
.page-h h1{font-size:clamp(2.4rem,5.4vw,4rem)!important;line-height:.95!important;letter-spacing:-.045em!important;font-weight:500!important;margin:0 0 1rem!important;font-feature-settings:"ss01" on}
.page-h .lead{font-size:1.0625rem;line-height:1.45;color:var(--ink);max-width:640px}
.chips{margin:0 0 1.25rem!important}
.chip{box-shadow:none;border:1px solid var(--silver,#e5e7eb);background:#fff;font-weight:500;font-size:.875rem}
.chip.soft{background:var(--color-lavender-mist);border-color:var(--color-lavender-mist);color:var(--ink)}

/* Callout = pill badge pastel (fill + 1px border sewarna) */
.callout{border-radius:var(--r-md);box-shadow:none!important;background:#fff;border:1px solid var(--silver,#e5e7eb);padding:1rem 1.25rem}
.callout.tip{background:#F4EEFF;border-color:#E5D6FF}
.callout.warn{background:var(--color-butter-cream);border-color:#F2DFA6}
.callout.ok{background:var(--color-mint-cream);border-color:#C9EBB0}
.callout.info{background:var(--color-sky-wash);border-color:#BFE6F0}
.callout>div:last-child>b:first-child{font-weight:500}
.meaning{background:var(--color-mint-cream)}

/* Kartu putih membulat di atas wash (tanpa border/shadow) */
.card,div[class*="st-key-chartcard"],div[class*="st-key-picker"],.illu,.take,.why-fun{border-radius:var(--r)!important;box-shadow:none!important;border:none!important}
.card{padding:1.5rem}
div[class*="st-key-chartcard"]{padding:1.25rem 1.5rem .5rem}
div[class*="st-key-picker"]{padding:1.25rem 1.25rem 1.25rem}
.card-h h3,.ct,.rt-t{font-weight:500;letter-spacing:-.015em}
.card-h h3{font-size:1.25rem}
.kpi{border-radius:24px;box-shadow:none;padding:1.1rem 1.25rem}
.kpi-v{font-weight:500;letter-spacing:-.03em;font-size:1.9rem}
.kpi-top .ic{border-radius:999px}
.mcard,.fgc,.qcard,.pcard,.pstep,.fl,.kc,.vcard,.dpc,.fgintro,.why-hero,.why-micc,.xcard,.take{border-radius:var(--r-md)!important;box-shadow:none!important}
.fgc:hover,div[class*="st-key-route_"]:not([class*="route_btn"]):hover{transform:none;box-shadow:none}
div[class*="st-key-route_"]:not([class*="route_btn"]){border-radius:var(--r-md);box-shadow:none}
.tcard,.fcell,.why-two>div,.xs,.pk-sum,.fghow,.dpt,.vt,.analogy,.xnote,.hero-bits-wrap{border-radius:var(--r-sm)!important}
.hero-bits-wrap{background:#fff}
.tcard{border:1px solid var(--silver,#e5e7eb)}
.tcard.win{background:#F4EEFF;border-color:#E5D6FF;box-shadow:none}
.pcard,.vcard,.mcard,.dpc,.fgintro,.why-hero{background:#fff!important;background-image:linear-gradient(165deg,color-mix(in srgb,var(--c,#8E6BE0) 10%,#fff) 0%,#fff 70%)!important}
.vcard.win{box-shadow:none}
.vcrown{background:var(--ink)!important;color:#fff}
.qr.win{background:var(--color-lavender-mist);box-shadow:none}
.qwin{background:var(--ink)}
.take.dark,.kc.dark{background:var(--color-carbon)}
.take.dark .big,.kc.dark .kbig{color:var(--color-lavender-mist)}
.pnum,.mstep .mn,.tips .tn,.xs>span,.pk-n,.fgn{background:var(--ink)}
.pk-n{color:var(--color-lavender-mist)}
.eq-c{background:var(--ink);color:#fff}
.eq-a{background:var(--color-sky-wash);color:var(--teal-text)}.eq-b{background:var(--color-lavender-mist);color:var(--lav-text)}
.why-micc{background:#fff!important;background-image:linear-gradient(135deg,var(--color-sky-wash),var(--color-lavender-mist))!important}
.why-pct{background:var(--color-mint-cream);color:var(--ok)}
.fgstar{background:var(--color-butter-cream);color:#8A5A00}
.fgbar,.why-bar,.vtrack,.bar,.sbar,.seg,.qv i{background:#EFEAE3}
.gauge-fill{background:linear-gradient(90deg,#E5D6FF,#030712)}
.hbit{background:#F4EFE9;border-color:transparent}
.hbit.on,.obit.b1{background:var(--ink);border-color:var(--ink);color:var(--color-lavender-mist)}
.obit.p1{background:var(--color-lavender-mist);border-color:#D6BFFA;color:#2E1A6B}
.obit.p1.b1{background:var(--ink);color:#fff;border-color:var(--ink)}
.obit.p2{background:var(--color-sky-wash);border-color:#BFE6F0;color:var(--teal-text)}
.obit.p2.b1{background:var(--teal-deep);color:#fff;border-color:var(--teal-deep)}
.obit.add{background:#4E9F17;border-color:#3C7D12;color:#fff}
.obit.del{background:#B45309;border-color:#8A4007;color:#fff}
.nt-c.p1{background:var(--color-lavender-mist);color:#2E1A6B}.nt-c.p2{background:var(--color-sky-wash);color:var(--teal-text)}
.nt-c.r.lo,.obit.rn.lo{background:var(--color-butter-cream)}
.nt-c.yes{background:var(--color-mint-cream);color:var(--ok)}
.fdot{box-shadow:none}
.tag-on{background:var(--color-lavender-mist);color:var(--ink)}
.cfgchip,.qh em{background:var(--color-lavender-mist);color:var(--ink)}
.qh em{background:#F4F1EC;color:var(--body)}
.qr.win{background:#F6F3EE}
.qwin{background:transparent;color:var(--ink);padding:0;margin-left:.5rem;font-weight:600}
.qv i{height:5px}
.qr.base{background:transparent;color:var(--muted)}
.qr.base .qm b,.qr.base .qv b,.qr.base .qs b{color:var(--muted)}
.kc .kn{background:var(--color-lavender-mist);color:var(--ink)}
.rt-n,.fl .n,.eyebrow{color:var(--ink)}
.lock{background:var(--color-sand-wash)}
.pk-sub{border-top-color:var(--silver,#e5e7eb)}
.mrow,.mstep,.srow,.goal-item,.ftbl td{border-bottom-color:var(--silver,#e5e7eb)}

/* Tabel HTML: bersih, tanpa garis vertikal */
.ftbl th{background:var(--color-sand-wash);border-bottom:none;color:var(--ink);font-weight:500}
.ftbl th:first-child{border-radius:var(--r-sm) 0 0 var(--r-sm)}.ftbl th:last-child{border-radius:0 var(--r-sm) var(--r-sm) 0}
.ftbl tbody tr:hover td{background:#FAF7F3}
.ftbl td{font-weight:400}
[data-testid="stDataFrame"]{border-radius:var(--r-md);box-shadow:none;border:1px solid var(--silver,#e5e7eb)} /* wadah st.dataframe */

/* Tombol: primer = raspberry pill (+ bayangan khas); sisanya = ghost pill */
.stButton>button,.stDownloadButton>button{border-radius:999px!important;border:1px solid var(--silver,#e5e7eb)!important;background:#fff!important;color:var(--ink)!important;
  box-shadow:none!important;font-weight:500!important;font-size:1rem!important;padding:.8rem 1.5rem!important}
.stButton>button:hover{background:var(--color-sand-wash)!important;border-color:var(--ink)!important;box-shadow:none!important}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{background:var(--color-raspberry-pulse)!important;border-color:var(--color-raspberry-pulse)!important;color:#fff!important;box-shadow:var(--sh-cta)!important}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{background:#e5106a!important;border-color:#e5106a!important}
.stButton>button[kind="primary"] p,.stButton>button[data-testid="stBaseButton-primary"] p{color:#fff!important;font-weight:500!important}

/* Pill pilihan (st.pills / segmented): terpilih = ink */
[data-testid="stButtonGroup"] button{border:1px solid var(--silver,#e5e7eb)!important;box-shadow:none!important;font-weight:500!important;background:#fff!important}
[data-testid="stButtonGroup"] button:hover{border-color:var(--ink)!important;box-shadow:none!important}
[data-testid="stButtonGroup"] button[aria-checked="true"],[data-testid="stButtonGroup"] button[data-testid$="Active"]{background:var(--ink)!important;border-color:var(--ink)!important;box-shadow:none!important}

/* Tab = pill; tab aktif = lavender */
[data-testid="stTabs"] [role="tablist"]{background:#fff;border-radius:999px;padding:.35rem;box-shadow:none}
[data-testid="stTab"]{font-weight:500;color:var(--muted)}
[data-testid="stTab"][aria-selected="true"]{background:var(--color-lavender-mist)!important;color:var(--ink)!important;font-weight:500!important;box-shadow:none}
[data-testid="stTabs"] [role="tabpanel"]{padding-top:1.25rem}

/* Expander, input, popover */
[data-testid="stExpander"] details{border-radius:var(--r-md)!important;box-shadow:none;background:#fff;border:none!important}
[data-testid="stExpander"] summary p{font-weight:500}
div[data-baseweb="select"]>div{border-radius:var(--r-sm)!important;box-shadow:none!important;border:1px solid var(--silver,#e5e7eb)!important}
div[data-baseweb="select"]:focus-within>div{box-shadow:0 0 0 3px rgba(142,107,224,.25)!important;border-color:var(--ink)!important}
[data-testid="stNumberInput"] input,[data-testid="stTextInput"] input{border-radius:var(--r-sm)!important}
div[data-baseweb="popover"]>div{border-radius:var(--r-sm)!important;border:1px solid var(--silver,#e5e7eb)!important;box-shadow:0 18px 40px -16px rgba(3,7,18,.25)!important}
div[data-baseweb="popover"] li[aria-selected="true"]{background:var(--color-lavender-mist)!important;color:var(--ink)!important}
span[data-baseweb="tag"]{background:var(--ink)!important}
[data-testid="stSlider"] [role="group"]>div[data-orientation="horizontal"]>div[data-rac][style*="absolute"]{box-shadow:0 0 0 5px var(--ink),0 4px 12px rgba(3,7,18,.35)!important}
[data-testid="stSliderThumbValue"]{box-shadow:none!important}

/* Footer "Next step" */
div[class*="st-key-nextstep"]{background:var(--color-sand-wash);border-radius:var(--r);padding:1.25rem 2rem;margin-top:4rem}
div[class*="st-key-nextstep"] .stButton>button{background:#fff!important;box-shadow:none!important}
div[class*="st-key-nextstep"] .stButton>button[kind="primary"],div[class*="st-key-nextstep"] .stButton>button[data-testid="stBaseButton-primary"]{background:var(--color-raspberry-pulse)!important;box-shadow:var(--sh-cta)!important}
div[class*="st-key-nextstep"] .stButton>button[kind="primary"] p,div[class*="st-key-nextstep"] .stButton>button[data-testid="stBaseButton-primary"] p{color:#fff!important}
.ns-t{color:var(--muted)}.ns-h{color:var(--ink);font-weight:500;letter-spacing:-.02em}
.foot{border-top-color:var(--silver,#e5e7eb)}

/* Hero Overview + Key Takeaways = kartu lavender */
.hero,.khero{background:var(--color-lavender-mist)!important;background-image:radial-gradient(55% 90% at 100% 0%,rgba(75,183,207,.30),transparent 65%),radial-gradient(50% 80% at 0% 100%,rgba(255,241,205,.9),transparent 60%)!important;
  color:var(--ink)!important;border-radius:var(--r)!important;box-shadow:none;padding:clamp(1.5rem,4vw,3rem)!important}
.hero::before,.hero::after,.khero::before{background:rgba(255,255,255,.35)}
.hero .ey,.khero .ey{background:#fff!important;color:var(--ink)!important;backdrop-filter:none;border:1px solid rgba(3,7,18,.08);font-weight:500;font-size:.875rem;padding:.5rem .9rem;border-radius:999px}
.hero h1,.khero h1{color:var(--ink)!important;font-weight:500!important;font-size:clamp(2.4rem,5.6vw,4.25rem)!important;line-height:.93!important;letter-spacing:-.05em!important;max-width:14ch;font-feature-settings:"ss01" on}
.khero h1{font-size:clamp(2rem,4.4vw,3.25rem)!important;max-width:20ch}
.hero h1 em,.khero h1 em{background:linear-gradient(transparent 62%,#fff1cd 62%)!important;-webkit-text-fill-color:currentColor!important;color:var(--ink)!important}
.hero p,.khero p{color:var(--ink)!important;font-size:1.0625rem;line-height:1.45}
.hero p b,.khero p b{color:var(--ink)}
.hero-stats div,.kst{background:#fff;border:none;border-radius:24px}
.hero-stats b,.kst b{color:var(--ink);font-weight:500;letter-spacing:-.03em}
.hero-stats span,.kst span{color:var(--muted)}
.fc{box-shadow:none;border-radius:var(--r-md)}
.fc.pk{background:var(--color-butter-cream);color:var(--ink)}
.fc.nv{background:var(--color-sky-wash);color:var(--ink)}
.fc.pk small,.fc.nv small{color:var(--muted);opacity:1}
.fc.pk i,.fc.nv i{background:rgba(3,7,18,.12)}
.fc.pk i u,.fc.nv i u{background:var(--ink)}
.fc.ring b{color:var(--ink)}
.fc.bt i.on{background:var(--ink)}

/* Tooltip bit */
[data-tip]::after{background:var(--ink);box-shadow:none}

@media(max-width:980px){.sec-h{margin-top:3.5rem!important}.block-container{padding:1rem 1.1rem 3rem!important}}
@media(max-width:640px){.sec-h{margin-top:3rem!important}.page-h,.hero,.khero{padding:1.5rem!important}.card{padding:1.15rem}}

/* ── perbaikan kontras & tooltip & footer sidebar ── */
:root{--color-steel:#4B5563;--steel:#4B5563}
/* kartu info persamaan "run": terang, kecuali total */
.eq-c{background:#F8F5F1!important;color:#4B5563!important}
.eq-c b{color:var(--ink)!important}
.eq-c.tot{background:var(--ink)!important;color:#E5E7EB!important}
.eq-c.tot b{color:#fff!important}
/* kartu gelap (takeaways): semua teks terang */
.kc.dark h4,.kc.dark .kbig,.kc.dark b,.kc.dark .kn{color:#fff!important}
.kc.dark p,.kc.dark .kbig small,.kc.dark .kt{color:#D1D5DB!important}
.kc.dark{background:#171717!important}
.hbit .bi{color:#4B5563}.hbit.on .bi{color:#D1D5DB}
.vbadge{color:color-mix(in srgb,var(--c) 68%,#000)}
.hero-bits-wrap{padding-bottom:1rem}
/* tooltip fitur: jangan terpotong kartu (desktop). data-tip dibaca di atas */
@media(min-width:981px){.hero-bits-wrap{overflow:visible!important}}
@media(max-width:980px){
  .hero-bits-wrap{padding-bottom:4.6rem!important}
  .hero-bits-wrap [data-tip]::after{bottom:auto;top:calc(100% + 9px)}
  .hero-bits-wrap [data-tip]::before{bottom:auto;top:calc(100% + 3px);border-top-color:transparent;border-bottom:6px solid var(--ink);border-top-width:0}
}
/* sidebar: "At a glance" + Glossary menempel di dasar, kecil (data-testid dari Streamlit) */
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{min-height:calc(100vh - 2rem);display:flex;flex-direction:column}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]>div{flex:1 1 auto;display:flex;flex-direction:column}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]>div>[data-testid="stVerticalBlock"]{flex:1 1 auto}
section[data-testid="stSidebar"] div:has(>.st-key-sbfoot){margin-top:auto;flex-shrink:0}
.st-key-sbfoot,.st-key-sbfoot>*{flex-shrink:0}
.st-key-sbfoot{padding-top:1.5rem;gap:.15rem!important}
.st-key-sbfoot .sb-lbl{font-size:.7rem;margin:0 0 .25rem .3rem}
.st-key-sbfoot .small{font-size:.74rem!important;line-height:1.5!important;margin-left:.3rem}
.st-key-sbfoot [data-testid="stExpander"]{margin-top:.2rem}
.st-key-sbfoot [data-testid="stExpander"] summary{padding:.3rem .3rem!important;min-height:0}
.st-key-sbfoot [data-testid="stExpander"] summary p{font-size:.78rem!important;color:#4B5563}
.pcard .pname{color:color-mix(in srgb,var(--c) 68%,#000)}
.st-key-sbfoot [data-testid="stMarkdown"] *{margin-bottom:0!important}
.st-key-sbfoot .sb-lbl{padding-bottom:.3rem}
.st-key-sbfoot .small{line-height:1.5!important}

/* ── header Streamlit jangan menangkap klik di 60px teratas (tab/pill yang sedang di atas layar tetap bisa ditekan) ── */
header[data-testid="stHeader"],header[data-testid="stHeader"] *{pointer-events:none}
header[data-testid="stHeader"] :is(button,a,[role="button"],input),header[data-testid="stHeader"] :is(button,a,[role="button"]) *{pointer-events:auto}
[data-testid="stMain"]{scroll-padding-top:5rem}

/* ── grid bit (crossover, mutation, SA): satu desain seragam ── */
.hero-bits-wrap{padding:1.25rem clamp(.8rem,1.6vw,1.5rem) 1.1rem}
.hero-bits-wrap .op-row{display:flex;align-items:center;gap:clamp(.5rem,1.2vw,1rem);margin:.75rem 0;min-width:0}
.hero-bits-wrap .op-lbl{width:clamp(76px,12%,132px)!important;flex:none;font-size:.88rem;font-weight:500;color:var(--ink)}
.hero-bits-wrap .op-lbl.lb-p1{color:#030712}.hero-bits-wrap .op-lbl.lb-p2{color:#1F6F85}
.hero-bits-wrap .op-strip{display:grid!important;grid-template-columns:repeat(12,minmax(0,1fr));flex:1 1 0!important;min-width:0;max-width:calc(12*50px + 11*12px);gap:clamp(4px,.6vw,12px)}
.hero-bits-wrap .obit{flex:none!important;min-width:0;width:100%!important;max-width:none!important;height:auto;aspect-ratio:1/1.12;min-height:0;border-radius:12px;font-size:clamp(.75rem,1.3vw,1rem);box-sizing:border-box;position:relative}
.hero-bits-wrap .obit .oi{font-size:clamp(.45rem,.8vw,.58rem);color:#4B5563}
.hero-bits-wrap .obit.b1 .oi,.hero-bits-wrap .obit.p1.b1 .oi,.hero-bits-wrap .obit.p2.b1 .oi{color:#E5E7EB}
/* bit biasa */
.hero-bits-wrap .obit{background:#F4EFE9;border:1.5px solid #E5E7EB;color:#4B5563}
.hero-bits-wrap .obit.b1{background:#030712;border-color:#030712;color:#fff}
/* induk 1 = lavender/ink, induk 2 = sky/teal (anak mewarisi warna induk asal) */
.hero-bits-wrap .obit.p1{background:#EFE6FF;border-color:#D6BFFA;color:#2E1A6B}
.hero-bits-wrap .obit.p1.b1{background:#030712;border-color:#030712;color:#fff}
.hero-bits-wrap .obit.p2{background:#DDF5FB;border-color:#A9DCEA;color:#1F6F85}
.hero-bits-wrap .obit.p2.b1{background:#237F97;border-color:#237F97;color:#fff}
/* bit yang ditukar: cincin amber tebal + tanda di atas kolomnya */
.hero-bits-wrap .obit.sw{outline:3px solid #E0A100;outline-offset:2px;z-index:1}
/* baris angka acak */
.hero-bits-wrap .obit.rn{background:#fff;border:1.5px dashed #C7CBD4;color:#4B5563;font-size:clamp(.55rem,1vw,.72rem);letter-spacing:-.02em}
.hero-bits-wrap .obit.rn.lo,.hero-bits-wrap .obit.fl{background:#FFF1CD;border:2px solid #E0A100;color:#5C3D00}
.hero-bits-wrap .obit.dim{background:transparent;border-color:transparent;color:#9CA3AF}
/* hasil mutasi */
.hero-bits-wrap .obit.add{background:#3C7D12;border-color:#3C7D12;color:#fff}.hero-bits-wrap .obit.add .oi{color:#E3F7D6}
.hero-bits-wrap .obit.del{background:#B45309;border-color:#B45309;color:#fff}.hero-bits-wrap .obit.del .oi{color:#FFF1CD}
/* legenda: swatch memakai warna yang sama persis dengan kotaknya */
.hero-bits-wrap .leg{gap:.6rem 1.3rem;margin-top:1rem}
.leg i{border-radius:5px;width:14px;height:14px}
.leg i.s-p1{background:#030712;box-shadow:0 0 0 3px #EFE6FF}
.leg i.s-p2{background:#237F97;box-shadow:0 0 0 3px #DDF5FB}
.leg i.s-sw{background:#fff;border:2px solid #E0A100;box-shadow:0 0 0 2px #FFF1CD}
.leg i.s-lo{background:#FFF1CD;border:2px solid #E0A100}
.leg i.s-add{background:#3C7D12}.leg i.s-del{background:#B45309}.leg i.s-on{background:#030712}
.leg .leg-note{color:#4B5563;font-weight:400}
@media(max-width:760px){.hero-bits-wrap{overflow-x:auto!important}.hero-bits-wrap .op-row{min-width:520px}}
.hero-bits-wrap .op-lbl{width:clamp(88px,15%,140px)!important;white-space:normal;line-height:1.2;overflow-wrap:anywhere}
.hero-bits-wrap .obit.fl{font-size:clamp(.8rem,1.4vw,1.1rem)}
/* panel Experiment Settings: judul dan tombol ★ Best boleh turun baris di kolom sempit */
[data-testid="stHorizontalBlock"]:has(>[data-testid="stColumn"]>[data-testid="stVerticalBlock"]>[class*="st-key-best_"]){flex-wrap:wrap!important;row-gap:.4rem}
[data-testid="stHorizontalBlock"]:has(>[data-testid="stColumn"]>[data-testid="stVerticalBlock"]>[class*="st-key-best_"])>[data-testid="stColumn"]{flex:1 1 auto!important;min-width:fit-content!important;width:auto!important}
/*RESKIN-END*/
</style>


"""
st.markdown(CSS, unsafe_allow_html=True)



# ═════════════════════════════════════════════════════════════════════════════
# Helper tampilan
# ═════════════════════════════════════════════════════════════════════════════
_CHART_N = itertools.count()
PLOT_CONFIG = {"displaylogo": False, "displayModeBar": False, "scrollZoom": False, "doubleClick": False, "showTips": False}


def html(s: str):
    """Render HTML. Spasi/baris baru dirapatkan supaya Markdown tidak menganggapnya blok kode."""
    st.markdown(re.sub(r"\s*\n\s*", " ", s.strip()), unsafe_allow_html=True)


def fmt(v, n=4):
    return "—" if v is None or pd.isna(v) else f"{float(v):.{n}f}"


def pct(v, n=1):
    return "—" if v is None or pd.isna(v) else f"{float(v) * 100:.{n}f}%"


def rgba(h: str, a: float) -> str:
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def _to_arrow_safe(df: pd.DataFrame):
    try:
        import pyarrow as pa
        cols = {}
        for col in df.columns:
            s = df[col]
            vals = s.tolist()
            if s.dtype == object or any(pd.isna(v) for v in vals if isinstance(v, float)):
                cleaned = [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in vals]
                types = {type(v) for v in cleaned if v is not None}
                if len(types) > 1 or any(t not in (int, float, bool, str) for t in types):
                    cleaned = [None if v is None else str(v) for v in cleaned]
                cols[str(col)] = cleaned
            else:
                cols[str(col)] = [v.item() if hasattr(v, "item") else v for v in vals]
        return pa.table(cols)
    except Exception:
        return df


def table(df: pd.DataFrame, height: int | None = None, key: str | None = None, **kw):
    args = dict(hide_index=True, width="stretch")
    if height:
        args["height"] = height
    if key:
        args["key"] = key
    st.dataframe(_to_arrow_safe(df), **args, **kw)


def style_fig(fig, h=340, title=None, subtitle=None, legend=True):
    """Gaya grafik modern: bersih, tanpa zoom, hover rapi. Legenda dipindah ke HTML di plot()."""
    fig.update_layout(
        template="plotly_white", height=int(h * 0.84), meta=(title, subtitle),
        paper_bgcolor=WHITE, plot_bgcolor=WHITE, margin=dict(l=6, r=10, t=10, b=6),
        font=dict(family=FONT_UI, size=12, color=BODY),
        hoverlabel=dict(bgcolor=WHITE, bordercolor="#D1D5DB", align="left",
                        font=dict(family=FONT_UI, size=12.5, color=INK)),
        showlegend=legend, dragmode=False, hovermode="closest",
    )
    ax = dict(automargin=True, fixedrange=True, ticks="", tickfont=dict(color=STEEL, size=11),
              title_font=dict(color=STEEL, size=11.5), title_standoff=10)
    fig.update_xaxes(showgrid=False, showline=True, linecolor="#E5E7EB", zeroline=False, **ax)
    fig.update_yaxes(showgrid=True, gridcolor="#EFEAE3", gridwidth=1, griddash="dot", zeroline=False, showline=False, **ax)
    return fig


_GLYPH = {"circle": "●", "square": "■", "diamond": "◆", "x": "✕", "cross": "✚", "triangle-up": "▲", "triangle-down": "▼", "star": "★"}


def _legend_items(fig):
    items, seen = [], set()
    for tr in fig.data:
        tp = getattr(tr, "type", "")
        if tp == "pie":
            cols = list(getattr(tr.marker, "colors", None) or [])
            for lb, c in zip(list(tr.labels or []), cols):
                if lb not in seen:
                    seen.add(lb); items.append((str(lb), c, "●", False))
            continue
        if getattr(tr, "showlegend", None) is False or not getattr(tr, "name", None):
            continue
        nm = str(tr.name)
        if nm in seen:
            continue
        col, dash, glyph = None, False, "●"
        ln = getattr(tr, "line", None)
        mk = getattr(tr, "marker", None)
        if ln is not None and isinstance(getattr(ln, "color", None), str):
            col = ln.color
            dash = bool(getattr(ln, "dash", None)) and ln.dash != "solid"
        if mk is not None:
            if isinstance(getattr(mk, "color", None), str):
                col = col or mk.color
            sy = getattr(mk, "symbol", None)
            if isinstance(sy, str):
                glyph = _GLYPH.get(sy.replace("-open", ""), "●")
        if tp == "bar":
            glyph = "■"
        if col is None:
            continue
        seen.add(nm); items.append((nm, col, glyph, dash))
    return items


def _modernize(fig):
    for an in fig.layout.annotations or []:
        if getattr(an, "yanchor", None) == "bottom" and getattr(an, "yref", None) == "paper" and not an.showarrow:
            an.font = dict(size=12, color=INK, family=FONT_UI)
    for tr in fig.data:
        tp = getattr(tr, "type", "")
        if tp == "scatter" and getattr(tr, "hovertemplate", None) is None and getattr(tr, "hoverinfo", None) in (None, "all"):
            tr.hovertemplate = "<b>%{fullData.name}</b><br>%{x:.4~g}  ·  %{y:.4~g}<extra></extra>"
    sc = [tr for tr in fig.data if getattr(tr, "type", "") == "scatter"]
    if len(sc) >= 2 and len(sc) == len(fig.data) and all(getattr(tr, "mode", None) == "lines" for tr in sc):
        try:
            same_x = len({tuple(np.round(np.asarray(tr.x, dtype=float), 6)) for tr in sc if tr.x is not None}) == 1
        except Exception:
            same_x = False
        for tr in sc:
            if getattr(tr, "hovertemplate", None) in (None, "<b>%{fullData.name}</b><br>%{x:.4~g}  ·  %{y:.4~g}<extra></extra>"):
                tr.hovertemplate = ("%{y:.4f}<extra>%{fullData.name}</extra>" if same_x
                                    else "<b>%{fullData.name}</b><br>%{x:.1f}  ·  %{y:.4f}<extra></extra>")
        fig.update_layout(hovermode="x unified" if same_x else "x", hoverdistance=-1)
        fig.update_xaxes(showspikes=True, spikemode="across", spikecolor="#C3CAEA", spikethickness=1, spikedash="dot", spikesnap="cursor")
    try:
        fig.update_traces(marker_cornerradius=7, selector=dict(type="bar"))
        fig.update_layout(bargap=0.38, bargroupgap=0.06)
    except Exception:
        pass
    n_sub = sum(1 for an in (fig.layout.annotations or []) if getattr(an, "yref", None) == "paper" and getattr(an, "yanchor", None) == "bottom")
    fig.update_layout(margin=dict(l=6, r=10, t=30 if n_sub else 10, b=6))
    return fig


def plot(fig, key=None):
    meta = fig.layout.meta
    title, subtitle = meta if isinstance(meta, tuple) else (meta if isinstance(meta, str) else None, None)
    items = _legend_items(fig) if fig.layout.showlegend is not False else []
    fig.update_layout(showlegend=False)
    _modernize(fig)
    with st.container(key=f"chartcard{next(_CHART_N)}"):
        if title:
            html(f'<div class="ct">{title}</div>')
        if subtitle:
            html(f'<div class="cs">{subtitle}</div>')
        if len(items) >= 2:
            lg = "".join(
                (f'<span><i class="d" style="border-color:{c}"></i>{n}</span>' if d else f'<span><b style="color:color-mix(in srgb,{c} 68%,#000)">{g}</b>{n}</span>')
                for n, c, g, d in items)
            html(f'<div class="lg">{lg}</div>')
        st.plotly_chart(fig, key=key, config=PLOT_CONFIG, width="stretch")


def section(title: str, subtitle: str = "", num: str | int | None = None):
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    n = f'<span class="nm">{num}</span>' if num is not None else ""
    html(f'<div class="sec-h"><h2>{n}{title}</h2>{sub}</div>')


def meaning(text: str):
    """Satu kalimat 'jadi apa artinya' di bawah grafik."""
    html(f'<div class="meaning"><b>Artinya</b><span>{text}</span></div>')


def callout(kind: str, title: str, text: str):
    ic = {"tip": "bulb", "warn": "alert", "ok": "check", "info": "info"}.get(kind, "info")
    html(f'<div class="callout {kind}"><div class="ci">{SVG[ic]}</div><div><b>{title}</b><span class="tx">{text}</span></div></div>')


def kpi_row(items: list[tuple], cols: int | None = None):
    """items: (warna, ikon, label, nilai, keterangan_html); cols = jumlah kolom tetap (opsional)"""
    parts = []
    for c, ic, lbl, val, sub in items:
        parts.append(
            f'<div class="kpi" style="--c:{c};--bgc:{rgba(c, .1)}"><div class="kpi-top"><span class="ic">{SVG.get(ic, "")}</span>{lbl}</div>'
            f'<div class="kpi-v">{val}</div><div class="kpi-s">{sub}</div></div>'
        )
    _cls = f" k{cols}" if cols else ""
    html(f'<div class="kpis{_cls}">{"".join(parts)}</div>')


def score_bars(items: list[tuple]) -> str:
    """items: (ikon, judul, sub, nilai_str, persen, warna)"""
    rows = []
    for ic_key, title, sub, vstr, pct_, col in items:
        filled = max(0, min(10, int(round(pct_ / 10.0))))
        segs = "".join(f'<div class="seg {"on" if i < filled else ""}" style="--c:{col}"></div>' for i in range(10))
        rows.append(
            f'<div class="goal-item"><div class="goal-top"><div class="goal-left">'
            f'<div class="goal-ic" style="--c:{col};--bgc:{rgba(col, .11)}">{SVG.get(ic_key, "")}</div>'
            f'<div><div class="goal-t">{title}</div><div class="goal-s">{sub}</div></div></div>'
            f'<div class="goal-pct">{vstr}</div></div><div class="segs">{segs}</div></div>'
        )
    return "".join(rows)


render_goal_bars = score_bars   # nama lama dipakai oleh bagian yang disalin


def chips(items: list[tuple[str, str]]) -> str:
    """items: (warna_titik atau '', teks)"""
    out = []
    for col, txt in items:
        dot = f'<span class="d" style="background:{col}"></span>' if col else ""
        out.append(f'<span class="chip">{dot}{txt}</span>')
    return f'<div class="chips">{"".join(out)}</div>'


def _set_state(key, val):
    st.session_state[key] = val



# ═════════════════════════════════════════════════════════════════════════════
# 5. REAL EXPERIMENT DATA LOADING (EXACT METADATA SCHEMA)
# ═════════════════════════════════════════════════════════════════════════════
STR_COLS = {
    "chromosome", "best_chromosome", "parent1", "parent2",
    "child1_pre_mutation", "child2_pre_mutation", "chromosome_before", "chromosome_after",
    "current_solution_before", "neighbor_solution", "current_solution_after",
    "best_solution_so_far", "sa_start_solution", "sa_best_solution",
    "points", "mutation_positions", "tournament1", "tournament2", "current_solution", "best_mask", "mask",
}


def find_csv(p: Path) -> Path | None:
    if p.exists():
        return p
    for ext in (".xz", ".gz"):
        q = p.with_name(p.name + ext)
        if q.exists():
            return q
    return None


@st.cache_data(show_spinner=False)
def rd(p: Path) -> pd.DataFrame:
    q = find_csv(p)
    if q is None:
        return pd.DataFrame()
    cols = pd.read_csv(q, nrows=0).columns
    dt = {c: str for c in cols if c in STR_COLS}
    return pd.read_csv(q, dtype=dt)


@st.cache_data(show_spinner=False)
def rj(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_json_list(val) -> list:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return []
    if isinstance(val, list):
        return val
    try:
        out = json.loads(str(val))
        return out if isinstance(out, list) else []
    except Exception:
        return []


def run_dir(row) -> Path:
    return RESULTS / str(row["dataset"]) / str(row["algorithm"]) / str(row["experiment_id"])


def has_full_logs(row) -> bool:
    d = run_dir(row)
    return find_csv(d / ("sa_steps.csv" if row["algorithm"] == "SA" else "population.csv")) is not None


@st.cache_data(show_spinner=False)
def load_summary() -> pd.DataFrame:
    df = pd.read_csv(SUMMARY)
    df = df.merge(PARAMS, on=["algorithm", "config_id"], how="left")
    df["k"] = df["k"].astype(int)
    df["seed"] = df["seed"].astype(int)
    return df


@st.cache_data(show_spinner=False)
def load_fold_sd() -> pd.DataFrame:
    """Simpangan baku antar lipatan luar (rata-rata lintas seed per lipatan) untuk tiap konfigurasi."""
    p = RESULTS / "experiment_summary_by_fold.csv"
    if not p.exists():
        return pd.DataFrame()
    want = ["dataset", "scenario", "algorithm", "config_id", "k", "fold", "seed", "accuracy", "f1_macro", "roc_auc"]
    df = pd.read_csv(p, usecols=lambda c: c in want)
    if "fold" not in df.columns:
        return pd.DataFrame()
    df["k"] = df["k"].astype(int)
    keys = ["dataset", "scenario", "algorithm", "config_id", "k"]
    df = df.drop_duplicates(keys + ["fold", "seed"])
    mets = [c for c in ["accuracy", "f1_macro", "roc_auc"] if c in df.columns]
    pf = df.groupby(keys + ["fold"], as_index=False)[mets].mean()
    sd = pf.groupby(keys, as_index=False)[mets].std(ddof=1)
    return sd.rename(columns={c: f"{c}_fsd" for c in mets})


@st.cache_data(show_spinner=False)
def load_groups(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "scenario", "algorithm", "config_id", "k"]
    num = [c for c in METRIC_LABEL if c in df.columns]
    agg = {c: "mean" for c in num}
    agg["seed"] = "count"
    g = df.groupby(keys, as_index=False).agg(agg).rename(columns={"seed": "n_seeds"})
    sd = df.groupby(keys, as_index=False)[num].std().rename(columns={c: f"{c}_sd" for c in num})
    out = g.merge(sd, on=keys, how="left").merge(PARAMS, on=["algorithm", "config_id"], how="left")
    fs = load_fold_sd()
    if not fs.empty:
        out = out.merge(fs, on=keys, how="left")
    return out


def best_row(df: pd.DataFrame):
    return df.sort_values(CRIT, ascending=ASC).iloc[0]


def feat_label(ds: str, raw_name: str) -> str:
    lab = DATASET_INFO.get(ds, {}).get("alias", {}).get(raw_name)
    if lab:
        return lab
    if ds == "Leukemia":
        n = _feat_num(raw_name)
        if n is not None:
            return f"Gen #{n}"
    return raw_name


def search_feature_names(meta: dict, ds: str) -> list[str]:
    """Map every bit position in chromosome (0..d-1) to its exact original feature name."""
    prefix = "Attr_" if ds == "Leukemia" else "feature_"
    idxs = meta.get("micc_selected_indices")
    if isinstance(idxs, list) and idxs:
        return [f"{prefix}{int(i) + 1}" for i in idxs]
    bm = str(meta.get("best_mask") or "")
    n = len(bm) if bm else int(meta.get("n_features_original") or DATASET_INFO.get(ds, {}).get("features", 0))
    return [f"{prefix}{i + 1}" for i in range(n)]


def selected_feature_names(meta: dict, ds: str, names: list[str]) -> list[str]:
    """Return exact selected feature names from metadata.json (selected_feature_names / best_mask)."""
    sfn = meta.get("selected_feature_names")
    if isinstance(sfn, list) and sfn:
        return [str(x) for x in sfn]
    sfi = meta.get("selected_feature_indices")
    if isinstance(sfi, list) and sfi:
        prefix = "Attr_" if ds == "Leukemia" else "feature_"
        return [f"{prefix}{int(i) + 1}" for i in sfi]
    bm = str(meta.get("best_mask") or "")
    if bm and len(bm) == len(names):
        return [names[i] for i, c in enumerate(bm) if c == "1"]
    return []


@st.cache_data(show_spinner=False)
def load_prep_split(ds: str):
    p = RESULTS / "preprocessing" / ds
    if not (p / "X_train.csv").exists():
        return None
    Xtr = pd.read_csv(p / "X_train.csv")
    Xte = pd.read_csv(p / "X_test.csv")
    ytr = pd.read_csv(p / "y_train.csv").iloc[:, 0].to_numpy()
    yte = pd.read_csv(p / "y_test.csv").iloc[:, 0].to_numpy()
    return Xtr, Xte, ytr, yte


@st.cache_data(show_spinner=False)
def load_micc_ranking(ds: str) -> pd.DataFrame:
    p = RESULTS / "preprocessing" / ds / "MICC_CLUSTER" / "micc_ranking_seed42.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_knn_tuning(ds: str) -> tuple[pd.DataFrame, dict]:
    return rd(RESULTS / "knn_tuning" / f"{ds}_tuning.csv"), rj(RESULTS / "knn_tuning" / f"{ds}_recommended_k.json")


@st.cache_data(show_spinner=False)
def load_raw_dataset(ds: str) -> tuple[pd.DataFrame, str]:
    def find(name: str) -> Path | None:
        for d in DATA_DIRS:
            if (d / name).exists():
                return d / name
        return None

    if ds == "WDBC":
        f = find("wdbc.data")
        if f is None:
            return pd.DataFrame(), ""
        cols = ["id", "diagnosis"] + [f"feature_{i}" for i in range(1, 31)]
        return pd.read_csv(f, header=None, names=cols).drop(columns=["id"]), "diagnosis"
    if ds == "SPECTF":
        f1, f2 = find("SPECTF.train"), find("SPECTF.test")
        if f1 is None or f2 is None:
            return pd.DataFrame(), ""
        cols = ["diagnosis"] + [f"feature_{i}" for i in range(1, 45)]
        return pd.concat([pd.read_csv(f1, header=None, names=cols), pd.read_csv(f2, header=None, names=cols)], ignore_index=True), "diagnosis"
    f = find("leukaemiamattest.csv")
    if f is None:
        return pd.DataFrame(), ""
    df = pd.read_csv(f)
    return df, df.columns[-1]


@st.cache_data(show_spinner=False)
def get_convergence(ds: str, alg: str, exp_id: str) -> pd.DataFrame:
    d = RESULTS / ds / alg / exp_id
    if alg == "SA":
        s = rd(d / "sa_steps.csv")
        if s.empty:
            return pd.DataFrame()
        return pd.DataFrame({"step": s["iteration"].astype(int), "best": s["best_fitness_so_far"].astype(float)})
    b = rd(d / "best.csv")
    if b.empty:
        return pd.DataFrame()
    pop = rd(d / "population.csv")
    mean_fit = pop.groupby("generation")["fitness"].mean() if not pop.empty else pd.Series(dtype=float)
    out = pd.DataFrame({"step": b["generation"].astype(int), "best": b["fitness"].astype(float)})
    out["mean_pop"] = out["step"].map(mean_fit)
    return out



@st.cache_data(show_spinner=False)
def load_baseline() -> pd.DataFrame:
    return rd(RESULTS / "baseline_metrics.csv")


@st.cache_data(show_spinner=False)
def feature_effect(ds: str) -> pd.DataFrame:
    """Seberapa kuat tiap fitur membedakan dua kelas (Cohen's d pada data train yang sudah distandarkan)."""
    split = load_prep_split(ds)
    if split is None:
        return pd.DataFrame()
    Xtr, _, ytr, _ = split
    cls = sorted(np.unique(ytr).tolist())
    if len(cls) != 2:
        return pd.DataFrame()
    a, b = Xtr[ytr == cls[0]], Xtr[ytr == cls[1]]
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / max(na + nb - 2, 1)).replace(0, np.nan)
    d = (b.mean() - a.mean()) / sp
    out = pd.DataFrame({"feature": Xtr.columns, "d": d.to_numpy()})
    out["abs_d"] = out["d"].abs()
    out["higher_in"] = np.where(out["d"] >= 0, cls[1], cls[0])
    return out.fillna(0.0)



# ═════════════════════════════════════════════════════════════════════════════
# Parameter: teks, urutan pilihan bertingkat, dan pemilih eksperimen
# ═════════════════════════════════════════════════════════════════════════════
PARAM_INFO = {
    "p_pop": ("Ukuran populasi", "Berapa banyak kandidat solusi dalam satu generasi."),
    "p_gens": ("Generasi maksimum", "Batas putaran evolusi. Berhenti lebih awal kalau 10 generasi berturut-turut tidak membaik."),
    "p_pc": ("Peluang crossover", "Seberapa sering dua induk saling bertukar bit."),
    "p_pm": ("Peluang mutasi", "Peluang tiap bit dibalik (0 jadi 1, atau sebaliknya)."),
    "p_mode": ("Mode peluang", "Tetap: peluang crossover (pc) dan mutasi (pm) sama di semua generasi. Adaptif: berubah otomatis, pc bergeser ke 0,60 dan pm turun sampai 20% nilai awalnya, jadi pencarian makin halus di akhir."),
    "p_T0": ("Suhu awal", "Makin tinggi, makin berani menerima solusi yang lebih buruk di awal."),
    "p_cooling": ("Faktor pendinginan", "Makin dekat ke 1, suhu turun makin pelan."),
    "p_iters": ("Jumlah langkah SA", "Batas langkah SA. Pada Hybrid, ini langkah SA untuk tiap agen populasi awal."),
}
PARAM_GROUPS = {
    "GA": [("Populasi dan generasi", ["p_pop", "p_gens"]), ("Crossover dan mutasi", ["p_pc", "p_pm", "p_mode"])],
    "SA": [("Suhu dan langkah", ["p_T0", "p_cooling", "p_iters"])],
}
PARAM_GROUPS["Hybrid_GA_SA"] = [
    ("Bagian GA: populasi dan generasi", ["p_pop", "p_gens"]),
    ("Bagian GA: crossover dan mutasi", ["p_pc", "p_pm", "p_mode"]),
    ("Bagian SA (tiap agen awal): suhu dan langkah", ["p_T0", "p_cooling", "p_iters"]),
]
PARAM_ORDER = {a: [c for _, cols in g for c in cols] for a, g in PARAM_GROUPS.items()}


def param_text(col: str, v) -> str:
    if col == "p_mode":
        return {"fixed": "Tetap", "adaptive": "Adaptif"}[v]
    if col in ("p_pc", "p_pm", "p_cooling"):
        return f"{v:.2f}".replace(".", ",")
    return str(int(v))


def _sort_opts(col: str, vals: list) -> list:
    if col == "p_mode":
        return [m for m in ("fixed", "adaptive") if m in vals]
    return sorted(vals)


def cfg_name(cid) -> str:
    """Parameter terbaca untuk satu config_id (menggantikan kode seperti GA-08-FIXED pada tampilan)."""
    try:
        row = PARAMS_BY_ID.loc[cid]
    except Exception:
        return str(cid)
    if row["algorithm"] == "SA":
        return (f"suhu awal {param_text('p_T0', row['p_T0'])}, pendinginan {param_text('p_cooling', row['p_cooling'])}, "
                f"{param_text('p_iters', row['p_iters'])} langkah")
    return (f"populasi {param_text('p_pop', row['p_pop'])}, {param_text('p_gens', row['p_gens'])} generasi, "
            f"crossover {param_text('p_pc', row['p_pc'])}, mutasi {param_text('p_pm', row['p_pm'])}, "
            f"{param_text('p_mode', row['p_mode']).lower()}")


def combo_label(alg: str, cid: str, row) -> str:
    parts = []
    if alg != "SA":
        parts.append(f"populasi {param_text('p_pop', row['p_pop'])}, {param_text('p_gens', row['p_gens'])} generasi, "
                     f"crossover {param_text('p_pc', row['p_pc'])}, mutasi {param_text('p_pm', row['p_pm'])}, "
                     f"{param_text('p_mode', row['p_mode']).lower()}")
    if alg != "GA":
        parts.append(f"suhu {param_text('p_T0', row['p_T0'])}, pendinginan {param_text('p_cooling', row['p_cooling'])}, "
                     f"{param_text('p_iters', row['p_iters'])} langkah")
    return " · ".join(parts)


def combo_sentence(alg: str, row) -> str:
    lines = []
    if alg != "SA":
        lines.append(f"<b>Bagian GA:</b> {int(row['p_pop'])} kandidat, maks. {int(row['p_gens'])} generasi, "
                     f"crossover {param_text('p_pc', row['p_pc'])}, mutasi {param_text('p_pm', row['p_pm'])} "
                     f"({param_text('p_mode', row['p_mode']).lower()})")
    if alg != "GA":
        t0, c, it = float(row["p_T0"]), float(row["p_cooling"]), int(row["p_iters"])
        real = math.ceil(math.log(TF / t0) / math.log(c))
        note = f" (suhu habis di sekitar langkah {real}, jadi berhenti lebih awal)" if real < it else ""
        name = "Bagian SA (tiap agen awal)" if alg == "Hybrid_GA_SA" else "SA"
        lines.append(f"<b>{name}:</b> suhu awal {int(t0)}, pendinginan {param_text('p_cooling', c)}, maks. {it} langkah{note}")
    return "<br>".join(lines)


def lock_chip(text: str, note: str = "hanya ini yang diuji"):
    html(f'<span class="lock">{SVG["lock"]}{text}<em>{note}</em></span>')


# ─────────────────────────────────────────────────────────────────────────────
# Pilihan bertingkat (cascading): setiap parameter hanya menampilkan nilai yang
# benar-benar punya hasil, mengikuti pilihan parameter sebelumnya.
# ─────────────────────────────────────────────────────────────────────────────
def resolve_cascade(cfg_table: pd.DataFrame, cols: list, prefix: str = "pf"):
    """Pilihan terakhir pengguna (`pf__<param>`) dipertahankan selama masih tersedia.
    Hanya bila nilainya tidak ada pada kombinasi yang tersisa, dipakai nilai dari kombinasi terbaik."""
    cand = cfg_table
    options = {}
    for c in cols:
        opts = _sort_opts(c, cand[c].unique().tolist())
        cur = st.session_state.get(f"{prefix}__{c}")
        if cur not in opts:
            cur = cand.sort_values(CRIT).iloc[0][c]
        st.session_state[f"eff__{c}"] = cur
        options[c] = opts
        cand = cand[cand[c] == cur]
    return cand.sort_values(CRIT).index[0], options


def _on_pick(wkey: str, ckey: str):
    v = st.session_state.get(wkey)
    if v is not None:                         # klik ulang pada pilihan aktif tidak boleh mengosongkan
        st.session_state[ckey] = v


def pill_select(label: str, options: list, ckey: str, fmt_fn=str, key: str | None = None, help: str | None = None, eff=None):
    """Pills satu pilihan. `ckey` menyimpan pilihan terakhir pengguna; `eff` = nilai yang sedang berlaku."""
    cur = eff if eff is not None else st.session_state.get(ckey)
    if cur not in options:
        cur = options[0]
        if eff is None:
            st.session_state[ckey] = cur
    wkey = key or f"w_{ckey}"
    st.session_state[wkey] = cur
    st.pills(label or "Pilihan", options, selection_mode="single", key=wkey, format_func=fmt_fn,
             on_change=_on_pick, args=(wkey, ckey), help=help,
             label_visibility="visible" if label else "collapsed")
    return cur


def param_cascade_ui(alg: str, cfg_table: pd.DataFrame, prefix: str, ns: str):
    """Pilihan parameter (vertikal). Nilai yang sudah dipilih tetap; hanya opsi yang punya hasil yang muncul."""
    _, options = resolve_cascade(cfg_table, PARAM_ORDER[alg], "pf")
    for title, cols in PARAM_GROUPS[alg]:
        html(f'<div class="pk-sub">{title}</div>')
        for c in cols:
            wkey = f"w_{ns}_{c}"
            st.session_state[wkey] = st.session_state[f"eff__{c}"]
            st.pills(PARAM_INFO[c][0], options[c], selection_mode="single", key=wkey, help=PARAM_INFO[c][1],
                     format_func=lambda v, c=c: param_text(c, v),
                     on_change=_on_pick, args=(wkey, f"pf__{c}"))


# ═════════════════════════════════════════════════════════════════════════════
# Data ringkasan & konteks eksperimen aktif
# ═════════════════════════════════════════════════════════════════════════════
if not SUMMARY.exists():
    html(f'<div class="page-h"><div class="eyebrow">Belum ada data</div><h1>Hasil eksperimen belum ditemukan</h1>'
         f'<p class="lead">File <code>results/experiment_summary.csv</code> belum ada di folder yang sama dengan <code>app.py</code>. '
         f'Jalankan notebook sampai bagian <b>17 (konsolidasi hasil)</b> dan <b>19 (dashboard)</b>, lalu pastikan folder <code>results/</code> '
         f'ikut diunggah.</p></div>')
    st.stop()

SUMM = load_summary()
GROUPS = load_groups(SUMM)
DATASETS = [d for d in DATASET_ORDER if d in SUMM["dataset"].unique()]
PARAMS_BY_ID = PARAMS.drop_duplicates("config_id").set_index("config_id")
N_COMBOS = len(SUMM)
N_FOLDS = int(SUMM["n_folds"].mode().iloc[0]) if "n_folds" in SUMM.columns else 1
N_RUNS = N_COMBOS * N_FOLDS

# ─────────────────────────────────────────────────────────────────────────────
# Navigasi
# ─────────────────────────────────────────────────────────────────────────────
PAGES = ["home", "data", "knn", "meta", "results", "compare", "conclusion", "method"]
PAGE_META = {
    "home": dict(nav="Overview", num="Start", short="Overview", title="Overview",
                 desc="Apa yang diteliti, kenapa penting, dan bagaimana membaca dashboard ini."),
    "data": dict(nav="1 · Meet the Data", num="Step 1", short="Data", title="Meet the Data",
                 desc="Tiga dataset medis, arti tiap fiturnya, dan kenapa fiturnya perlu disaring."),
    "knn": dict(nav="2 · How KNN Works", num="Step 2", short="KNN", title="How KNN Works",
                desc="KNN menebak kelas dari tetangga terdekat. Coba sendiri dan lihat kenapa fitur berlebih merugikan."),
    "meta": dict(nav="3 · Feature Selection", num="Step 3", short="Selection", title="Feature Selection",
                 desc="GA, SA, dan Hybrid memilih subset fitur terbaik. Lihat prosesnya langkah demi langkah."),
    "results": dict(nav="4 · Results", num="Step 4", short="Results", title="Results",
                    desc="Siapa yang paling akurat, paling hemat fitur, dan paling cepat."),
    "compare": dict(nav="5 · Compare", num="Step 5", short="Compare", title="Compare",
                    desc="Pilih metode, parameter, dan dataset yang ingin kamu adu."),
    "conclusion": dict(nav="6 · Key Takeaways", num="Step 6", short="Takeaways", title="Key Takeaways",
                      desc="Apa yang bisa disimpulkan dari penelitian ini."),
    "method": dict(nav="Methodology", num="Appendix", short="Method", title="Methodology",
                   desc="Rancangan eksperimen, rumus, dan keterbatasan."),
}
if st.session_state.get("nav") not in PAGES:
    st.session_state["nav"] = "home"


# ─────────────────────────────────────────────────────────────────────────────
# Konteks aktif: dataset, skenario, algoritma, parameter, k
# ─────────────────────────────────────────────────────────────────────────────
def apply_best(ds: str):
    """Atur ulang semua pilihan ke hasil dengan fitness validasi terbaik pada dataset `ds`."""
    sub = GROUPS[GROUPS["dataset"] == ds]
    br = best_row(sub)
    alg = br["algorithm"]
    st.session_state["pf_scen"] = br["scenario"]
    st.session_state["pf_alg"] = alg
    for c in PARAM_ORDER[alg]:
        st.session_state[f"pf__{c}"] = PARAMS_BY_ID.loc[br["config_id"]][c]
    st.session_state["pf_k"] = int(br["k"])
    st.session_state["pf_init"] = True


def resolve_context() -> dict:
    ds = st.session_state.get("ctx_ds")
    if ds not in DATASETS:
        ds = DATASETS[0]
        st.session_state["ctx_ds"] = ds
    if not st.session_state.get("pf_init"):
        apply_best(ds)
    sub_ds = GROUPS[GROUPS["dataset"] == ds]
    scens = [s for s in ["MICC_CLUSTER", "direct"] if s in sub_ds["scenario"].unique()]
    scen = st.session_state.get("pf_scen")
    if scen not in scens:
        scen = scens[0]
    algs = [a for a in ALG_KEYS if a in sub_ds[sub_ds["scenario"] == scen]["algorithm"].unique()]
    alg = st.session_state.get("pf_alg")
    if alg not in algs:
        alg = algs[0]
    sub_al = sub_ds[(sub_ds["scenario"] == scen) & (sub_ds["algorithm"] == alg)]
    cfg_table = sub_al.sort_values(CRIT).drop_duplicates("config_id").set_index("config_id")
    cfg, _ = resolve_cascade(cfg_table, PARAM_ORDER[alg], "pf")
    sub_cf = sub_al[sub_al["config_id"] == cfg]
    ks = sorted(int(k) for k in sub_cf["k"].unique())
    kval = st.session_state.get("pf_k")
    if kval not in ks:
        kval = int(best_row(sub_cf)["k"])
    return dict(ds=ds, scens=scens, scen=scen, algs=algs, alg=alg, cfg=cfg, cfg_table=cfg_table,
                prefix="pf", ks=ks, k=int(kval), sub_ds=sub_ds, sub_al=sub_al, sub_cf=sub_cf)


C = resolve_context()
DS, SCEN, ALG, CFG, KVAL = C["ds"], C["scen"], C["alg"], C["cfg"], C["k"]
cfg_table, PCOLS = C["cfg_table"], PARAM_ORDER[ALG]
runs_match = SUMM[(SUMM["dataset"] == DS) & (SUMM["scenario"] == SCEN) & (SUMM["algorithm"] == ALG)
                  & (SUMM["config_id"] == CFG) & (SUMM["k"] == KVAL)].sort_values("seed")
_s42 = runs_match[runs_match["seed"] == 42]
ROW = _s42.iloc[0] if not _s42.empty else runs_match.iloc[0]
GM = C["sub_cf"][C["sub_cf"]["k"] == KVAL].iloc[0]
RDIR = run_dir(ROW)
META = rj(RDIR / "metadata.json")
NAMES = search_feature_names(META, DS)
SEL_FEATS = selected_feature_names(META, DS, NAMES)
BEST_MASK = str(META.get("best_mask") or "")


# ─────────────────────────────────────────────────────────────────────────────
# Panel pemilih eksperimen (dipakai di halaman Seleksi fitur dan Hasil)
# ─────────────────────────────────────────────────────────────────────────────
def dataset_picker(key: str = "dspick"):
    """Pilih dataset saja (halaman Data dan KNN)."""
    pill_select("Pilih dataset", DATASETS, "ctx_ds", lambda d: f"{d} · {DS_EMOJI_FREE_TAG[d]}", key=f"w_{key}")


def experiment_picker(ns: str = "main", intro: bool = True):
    """Panel kontrol: semua pilihan terlihat sekaligus dan hasil langsung berubah (tanpa expander)."""
    with st.container(key=f"picker_{ns}"):
        h1, h2 = st.columns([1.5, 1], vertical_alignment="center")
        with h1:
            html('<div style="font-size:1.02rem;font-weight:500;color:#030712;letter-spacing:-.01em;white-space:nowrap;padding:.2rem 0">Experiment Settings</div>')
        with h2:
            if st.button("★ Best", key=f"best_{ns}", width="stretch",
                         help="Kembali ke kombinasi dengan fitness validasi terbaik pada dataset ini."):
                apply_best(DS)
                st.rerun()
        html('<div class="pk-hint">Bingung mulai dari mana? Tekan <b>★ Best</b> untuk memuat kombinasi terbaik di dataset ini, lalu ubah satu per satu.</div>')
        html('<div class="pk-h"><span class="pk-n">1</span><span class="pk-t">Dataset</span></div>')
        pill_select("", DATASETS, "ctx_ds", str, key=f"w_ds_{ns}")
        html('<div class="pk-h"><span class="pk-n">2</span><span class="pk-t">Feature set</span></div>')
        pill_select("", C["scens"], "pf_scen", lambda v: SCEN_BTN[v], key=f"w_sc_{ns}", eff=SCEN)
        html('<div class="pk-h"><span class="pk-n">3</span><span class="pk-t">Algorithm</span></div>')
        pill_select("", C["algs"], "pf_alg", lambda v: ALG_SHORT[v], key=f"w_al_{ns}", eff=ALG)
        html('<div class="pk-h"><span class="pk-n">4</span><span class="pk-t">Parameters</span></div>')
        param_cascade_ui(ALG, cfg_table, C["prefix"], ns)
        html('<div class="pk-sub">KNN: jumlah tetangga</div>')
        pill_select("", C["ks"], "pf_k", lambda v: f"k = {v}", key=f"w_k_{ns}", eff=KVAL)
        html(f'<div class="pk-sum"><b>{ALG_SHORT[ALG]}</b> · {DS} · {SCEN_NAME[SCEN]} · k = <b>{KVAL}</b><br>'
             f'<span class="small">{combo_sentence(ALG, cfg_table.loc[CFG])}</span></div>')


def ctx_chips() -> str:
    return chips([(ALG_COLOR[ALG], f"{ALG_SHORT[ALG]} · {cfg_name(CFG)}"), (TURQ, f"{DS} · {DATASET_INFO[DS]['samples']} sampel"),
                  (PRIMARY, f"{SCEN_NAME[SCEN]} · k = {KVAL}")])



# ═════════════════════════════════════════════════════════════════════════════
# Sidebar, stepper, header halaman, navigasi lanjut
# ═════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    html('<div class="brand"><div class="brand-mark">'
         + "".join(f'<i class="{"on" if i in (0, 4, 5, 7) else ""}"></i>' for i in range(9))
         + '</div><div><div class="brand-t">META·FS</div><div class="brand-s">Feature Selection Lab</div></div></div>')
    html('<div class="sb-lbl" style="margin-top:0">Menu</div>')
    page = st.radio("Navigasi", PAGES, key="nav", label_visibility="collapsed", format_func=lambda p: PAGE_META[p]["nav"])
    # wash pastel per halaman (lihat DESIGN.md: kartu putih di atas permukaan pastel)
    _WASH = {"home": "#F4EEFF", "data": "#DDF5FB", "knn": "#E3F7D6", "meta": "#FFF1CD",
             "results": "#F4EFE9", "compare": "#DDF5FB", "conclusion": "#F4EEFF", "method": "#F4EFE9"}
    st.markdown(f"<style>:root{{--wash:{_WASH.get(page, '#F4EEFF')}}}</style>", unsafe_allow_html=True)
    with st.container(key="sbfoot"):  # layout saja: menempelkan blok ini ke dasar sidebar lewat CSS
        html('<div class="sb-lbl">At a glance</div>')
        html(f'<div class="small" style="line-height:1.7"><b style="color:{INK}">{N_RUNS:,}</b> run eksperimen<br>'
             f'<b style="color:{INK}">{len(DATASETS)}</b> dataset · <b style="color:{INK}">3</b> metode · <b style="color:{INK}">5</b> seed · <b style="color:{INK}">{N_FOLDS}</b> lipatan</div>')
        with st.expander("Glossary"):
            html(
                f'<div style="font-size:.88rem;line-height:1.65;color:{BODY}">'
                '<b>Feature</b>: satu kolom data, misalnya radius sel.<br>'
                '<b>Chromosome</b>: deretan bit 0/1. Bit 1 berarti fitur dipakai.<br>'
                '<b>Fitness</b>: skor sebuah solusi. Makin kecil makin baik.<br>'
                '<b>Crossover</b>: dua induk bertukar sebagian bit.<br>'
                '<b>Mutation</b>: membalik bit secara acak.<br>'
                '<b>Temperature</b>: pada SA, seberapa berani menerima solusi yang lebih buruk.<br>'
                '<b>KNN</b>: menebak kelas dari k data paling mirip.<br>'
                '<b>MICC</b>: filter awal yang menjaga fitur relevan dan tidak duplikat.<br>'
                '<b>Seed</b>: angka awal pengacak. 5 seed berarti tiap eksperimen diulang 5 kali.<br>'
                '<b>Validasi silang</b>: data dibagi 5 lipatan. Tiap lipatan sekali menjadi data uji, lalu hasilnya dirata-ratakan.'
                '</div>')


def render_journey():
    path = PAGES[:7]
    if page not in path:
        return
    idx = path.index(page)
    steps = []
    for i, p in enumerate(path):
        state = "done" if i < idx else ("active" if i == idx else "todo")
        mark = "✓" if state == "done" else ("⌂" if i == 0 else str(i))
        steps.append(f'<div class="stp {state}"><span class="dot">{mark}</span><span class="tx">{PAGE_META[p]["short"]}</span></div>')
    html(f'<div class="stepper">{"<div class=stp-line></div>".join(steps)}</div>')


def page_header(title: str, lead: str, extra: str = ""):
    render_journey()
    lead_html = f'<p class="lead">{lead}</p>' if lead else ""
    html(f'<div class="page-h"><div class="eyebrow">{PAGE_META[page]["num"]}</div><h1>{title}</h1>{lead_html}{extra}</div>')


def render_next_step():
    idx = PAGES.index(page)
    path = PAGES[:7]
    if page not in path:
        return
    with st.container(key="nextstep"):
        c_txt, c_prev, c_next = st.columns([2.6, 0.9, 1.3], vertical_alignment="center")
        with c_txt:
            if idx < len(path) - 1:
                nxt = path[idx + 1]
                html(f'<div class="ns-t">Berikutnya · {PAGE_META[nxt]["num"]}</div><div class="ns-h">{PAGE_META[nxt]["title"]}</div>')
            else:
                html('<div class="ns-t">Selesai</div><div class="ns-h">Kamu sudah menyelesaikan seluruh alur. Lihat Methodology kalau ingin detail rancangan eksperimen.</div>')
        with c_prev:
            if idx > 0:
                st.button("← Back", key="ns_prev", width="stretch", on_click=_set_state, args=("nav", path[idx - 1]))
        with c_next:
            if idx < len(path) - 1:
                st.button("Next →", key="ns_next", width="stretch", type="primary", on_click=_set_state, args=("nav", path[idx + 1]))
            else:
                st.button("Methodology →", key="ns_meth", width="stretch", type="primary", on_click=_set_state, args=("nav", "method"))


def render_footer():
    credit = ""
    if AUTHOR_NAME or COURSE_NAME:
        credit = f'<div>{("<b>" + AUTHOR_NAME + "</b>") if AUTHOR_NAME else ""}{" · " if AUTHOR_NAME and COURSE_NAME else ""}{COURSE_NAME}</div>'
    html(f'<div class="foot"><div><b>META·FS</b> · {PROJECT_TITLE}<br>Semua angka dibaca langsung dari hasil {N_RUNS:,} run eksperimen di folder <code>results/</code>.</div>{credit}</div>')



def render_hero_bit_grid(chrom: str, names: list[str], start: int = 0, limit: int = 40, header_html: str = ""):
    end = min(len(chrom), start + limit)
    tiles = []
    for i in range(start, end):
        b = chrom[i]
        fn = feat_label(DS, names[i]) if i < len(names) else f"F{i + 1}"
        tiles.append(
            f'<div class="hbit {"on" if b == "1" else ""}" data-tip="Fitur ke-{i + 1} · {fn}&#10;{"✓ DIPAKAI (bit 1)" if b == "1" else "✗ DIBUANG (bit 0)"}">'
            f'<span class="bv">{b}</span><span class="bi">{i}</span></div>'
        )
    html(
        f'<div class="card">'
        f'{header_html}'
        f'<div class="hero-bits-grid" style="margin-top:.65rem">{"".join(tiles)}</div>'
        f'<div class="leg" style="margin-top:.85rem;margin-bottom:0">'
        f'<span><i style="background:{TURQ}"></i>Bit 1 = fitur dipakai</span>'
        f'<span><i style="background:#E5E7F1"></i>Bit 0 = fitur dibuang</span>'
        f'<span style="margin-left:auto;color:{STEEL}">Arahkan kursor ke kotak untuk melihat nama fiturnya</span>'
        f'</div></div>'
    )


def render_big_crossover(p1: str, p2: str, c1: str, c2: str, swap_pts: list[int], names: list[str], start: int, width: int = 20, rkey: str = ""):
    sw = set(int(x) for x in swap_pts)
    end = min(len(p1), start + width)

    def _row(bits, cls_fn):
        cells = []
        for i in range(start, end):
            fn = feat_label(DS, names[i]) if i < len(names) else f"F{i + 1}"
            cells.append(f'<div class="obit {cls_fn(i, bits[i])}" data-tip="Fitur ke-{i + 1} · {fn}&#10;{"✓ dipakai (bit 1)" if bits[i] == "1" else "✗ dibuang (bit 0)"}"><span>{bits[i]}</span><span class="oi">{i}</span></div>')
        return "".join(cells)

    mask_row = "".join(
        f'<div class="obit {"mk fl" if i in sw else "dim"}">{"⇅" if i in sw else "·"}</div>'
        for i in range(start, end)
    )
    def _mk_cls(base, i, b):
        return f"{base} {'b1' if b == '1' else ''} {'sw' if i in sw else ''}".strip()

    rnd = _rand_row(len(p1), sw, 0.5, start, end, rkey or "cx", "lo")
    r_p1 = _row(p1, lambda i, b: _mk_cls("p1", i, b))
    r_p2 = _row(p2, lambda i, b: _mk_cls("p2", i, b))
    r_c1 = _row(c1, lambda i, b: _mk_cls("p2" if i in sw else "p1", i, b))
    r_c2 = _row(c2, lambda i, b: _mk_cls("p1" if i in sw else "p2", i, b))

    html(
        f'<div class="hero-bits-wrap">'
        f'<div class="op-row"><span class="op-lbl lb-p1">Induk 1</span><span class="op-strip">{r_p1}</span></div>'
        f'<div class="op-row"><span class="op-lbl lb-p2">Induk 2</span><span class="op-strip">{r_p2}</span></div>'
        f'<div class="op-row"><span class="op-lbl">Angka acak r</span><span class="op-strip">{rnd}</span></div>'
        f'<div class="op-row"><span class="op-lbl">Titik tukar</span><span class="op-strip">{mask_row}</span></div>'
        f'<div class="op-row"><span class="op-lbl">Anak 1</span><span class="op-strip">{r_c1}</span></div>'
        f'<div class="op-row"><span class="op-lbl">Anak 2</span><span class="op-strip">{r_c2}</span></div>'
        f'<div class="leg" style="margin-top:.9rem;margin-bottom:0">'
        f'<span><i class="s-p1"></i>Dari induk 1</span>'
        f'<span><i class="s-p2"></i>Dari induk 2</span>'
        f'<span><i class="s-sw"></i>Bit yang ditukar (⇅)</span>'
        f'<span><i class="s-lo"></i>Angka acak r di bawah batas (terpilih)</span>'
        f'<span class="leg-note">Warna pekat = bit 1, warna pucat = bit 0</span>'
        f'<span style="margin-left:auto;color:{STEEL}">Menampilkan bit ke-{start} sampai {end - 1} dari {len(p1)}</span>'
        f'</div></div>'
    )


def render_big_mutation(before: str, after: str, flip_pts: list[int], names: list[str], start: int, width: int = 20, lbl_a="Sebelum", lbl_b="Sesudah", pm: float = 0.0, rkey: str = ""):
    fl = set(int(x) for x in flip_pts)
    end = min(len(before), start + width)
    bef_cells, arr_cells, aft_cells = [], [], []
    for i in range(start, end):
        fn = feat_label(DS, names[i]) if i < len(names) else f"F{i + 1}"
        bef_cells.append(f'<div class="obit {"b1" if before[i]=="1" else ""}" data-tip="Fitur ke-{i + 1} · {fn}&#10;{"✓ dipakai (bit 1)" if before[i] == "1" else "✗ dibuang (bit 0)"}"><span>{before[i]}</span><span class="oi">{i}</span></div>')
        if i in fl:
            c_cls = "add" if after[i] == "1" else "del"
            arr_cells.append('<div class="obit mk fl">↓</div>')
            aft_cells.append(f'<div class="obit {c_cls}" data-tip="Fitur ke-{i + 1} · {fn}&#10;berubah {before[i]} → {after[i]}"><span>{after[i]}</span><span class="oi">{i}</span></div>')
        else:
            arr_cells.append('<div class="obit dim">·</div>')
            aft_cells.append(f'<div class="obit {"b1" if after[i]=="1" else ""}" data-tip="Fitur ke-{i + 1} · {fn}&#10;{"✓ dipakai (bit 1)" if after[i] == "1" else "✗ dibuang (bit 0)"}"><span>{after[i]}</span><span class="oi">{i}</span></div>')

    rnd_row = (f'<div class="op-row"><span class="op-lbl">Angka acak r</span><span class="op-strip">{_rand_row(len(before), fl, pm, start, end, rkey or "mut", "lo")}</span></div>' if pm > 0 else "")
    html(
        f'<div class="hero-bits-wrap">'
        f'<div class="op-row"><span class="op-lbl">{lbl_a}</span><span class="op-strip">{"".join(bef_cells)}</span></div>'
        f'{rnd_row}'
        f'<div class="op-row"><span class="op-lbl">Dibalik</span><span class="op-strip">{"".join(arr_cells)}</span></div>'
        f'<div class="op-row"><span class="op-lbl">{lbl_b}</span><span class="op-strip">{"".join(aft_cells)}</span></div>'
        f'<div class="leg" style="margin-top:.9rem;margin-bottom:0">'
        f'<span><i class="s-add"></i>0 → 1 ditambahkan</span>'
        f'<span><i class="s-del"></i>1 → 0 dibuang</span>'
        f'<span><i class="s-on"></i>Aktif (1)</span>'
        f'<span><i class="s-lo"></i>Angka acak r di bawah batas (dibalik)</span>'
        f'<span style="margin-left:auto;color:{STEEL}">Menampilkan bit ke-{start} sampai {end - 1} dari {len(before)}</span>'
        f'</div></div>'
    )


def _seed_of(key: str) -> int:
    import hashlib
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


def _rand_row(n_all: int, hit: set, thr: float, start: int, end: int, key: str, lo_cls: str) -> str:
    """Angka acak ilustrasi, konsisten dengan log: r < thr tepat di posisi yang berubah."""
    rng = np.random.default_rng(_seed_of(key))
    cells = []
    for i in range(n_all):
        r = float(rng.uniform(0.01, max(thr - 0.005, 0.02))) if i in hit else float(rng.uniform(min(thr + 0.005, 0.97), 0.99))
        if start <= i < end:
            cells.append(f'<div class="obit rn {lo_cls if i in hit else ""}" data-tip="r = {r:.2f}&#10;{"< " if i in hit else "≥ "}{thr:g} → {"berubah" if i in hit else "tetap"}">{f"{r:.2f}"[1:]}</div>')
    return "".join(cells)

def _render_hybrid_sa_phase(hi: pd.DataFrame, sa_local: pd.DataFrame):
    """Tahap 1 Hybrid (SAGA): SA pada setiap agen populasi awal, hasilnya menjadi populasi awal GA."""
    h = hi.copy()
    h["fb"] = h["fitness_before_sa"].astype(float)
    h["fa"] = h["fitness_after_sa"].astype(float)
    h["ok"] = h["integrated"].astype(str).str.lower() == "true"
    n, n_ok = len(h), int(h["ok"].sum())
    html(f'<div class="card"><div class="card-h"><h3>Stage 1 · SA on Every Initial Agent</h3>'
         f'<span>sebelum GA mulai</span></div>'
         f'<p class="small">Sebelum evolusi dimulai, SA dijalankan pada setiap agen populasi awal. Hasil terbaik SA menggantikan agen itu, '
         f'sehingga GA berangkat dari populasi yang sudah lebih baik. Rata-rata fitness agen turun dari <b>{h["fb"].mean():.4f}</b> menjadi <b>{h["fa"].mean():.4f}</b>; '
         f'<b>{n_ok} dari {n}</b> agen membaik.</p></div>')
    rows = "".join(
        f'<tr><td><b>{r["individual_id"]}</b></td><td>{r["fb"]:.5f}</td><td>{r["fa"]:.5f}</td>'
        f'<td style="color:{"#12A3A7" if r["ok"] else "#6B7280"};font-weight:500">{r["fb"] - r["fa"]:+.5f}</td></tr>'
        for _, r in h.iterrows())
    with st.expander(f"Lihat fitness tiap agen sebelum dan sesudah SA ({n} agen)"):
        html('<table class="ftbl"><thead><tr><th>Agen</th><th>Fitness awal</th><th>Fitness setelah SA</th><th>Selisih</th></tr></thead>'
             f'<tbody>{rows}</tbody></table>')
        if not sa_local.empty:
            ids = sa_local["individual_id"].dropna().unique().tolist()
            pick = st.selectbox("Telusuri jejak SA satu agen", ids, key=f"hsa_i_{RDIR.name}")
            _render_sa_stage(sa_local[sa_local["individual_id"] == pick].reset_index(drop=True), prefix=f"hsa_{RDIR.name}_{pick}")




def _tbl(head: list, rows: list, cur_idx: int, maxh: str = "15rem") -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = []
    for i, cells in enumerate(rows):
        cls = ' class="cur"' if i == cur_idx else ""
        body.append(f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return f'<div class="rtw" style="max-height:{maxh}"><table class="rtb"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _gen_table(pop: pd.DataFrame, cross: pd.DataFrame, mut: pd.DataFrame, gen: int):
    gens = sorted(pop["generation"].astype(int).unique().tolist())
    rows, prev_best = [], None
    for g in gens:
        pg = pop[pop["generation"].astype(int) == g]
        b = pg.loc[pg["fitness"].idxmin()]
        bf = float(b["fitness"])
        if g == 0:
            trend = "awal"
        else:
            trend = '<span class="ok">↓ membaik</span>' if bf < prev_best - 1e-12 else '<span class="mu">= sama</span>'
        prev_best = bf
        if not cross.empty and g > 0:
            cg = cross[cross["generation"].astype(int) == g]
            n_cx = int((cg["crossover_applied"].astype(str).str.lower() == "true").sum())
            cx = f"{n_cx}/{len(cg)}"
        else:
            cx = "-"
        if not mut.empty and g > 0:
            mg = mut[mut["generation"].astype(int) == g]
            fl = sum(len(load_json_list(x)) for x in mg["mutation_positions"])
        else:
            fl = "-"
        rows.append([g, f"{bf:.5f}", f"{float(pg['fitness'].mean()):.5f}", int(b["n_selected"]), cx, fl, trend])
    cur = gens.index(gen) if gen in gens else -1
    html('<div class="card"><div class="card-h"><h3>Ringkasan semua generasi</h3><span>baris menyala = generasi dilihat</span></div>'
         + _tbl(["Gen", "Fitness terbaik", "Rata-rata fitness", "Fitur terbaik", "Crossover", "Bit termutasi", "Terbaik"], rows, cur)
         + '<p class="rtn">Crossover = pasangan yang benar-benar bertukar dari seluruh pasangan. Bit termutasi = jumlah bit yang dibalik pada generasi itu.</p></div>')


def _sa_table(sa: pd.DataFrame, it: int):
    rows, cur = [], -1
    for i, r in enumerate(sa.itertuples(index=False)):
        d = float(r.delta_fitness)
        acc = str(r.accepted).lower() == "true"
        if d <= 0:
            res = '<span class="ok">✓ lebih baik</span>'
        elif acc:
            res = '<span class="wr">✓ lewat peluang</span>'
        else:
            res = '<span class="bd">✗ ditolak</span>'
        if int(r.iteration) == it:
            cur = i
        rows.append([int(r.iteration), f"{float(r.temperature):.1f}", int(r.neighbor_bit_index), f"{d:+.4f}",
                     "1.00" if d <= 0 else f"{float(r.acceptance_probability):.2f}", "-" if d <= 0 else f"{float(r.random_number):.2f}",
                     res, f"{float(r.best_fitness_so_far):.4f}"])
    n_acc = sum(1 for r in sa.itertuples(index=False) if str(r.accepted).lower() == "true")
    html(f'<div class="card"><div class="card-h"><h3>Ringkasan semua iterasi</h3><span>baris menyala = iterasi dilihat · {n_acc} dari {len(sa)} diterima</span></div>'
         + _tbl(["Iter", "Suhu T", "Bit dibalik", "Δ fitness", "Peluang P", "Angka acak r", "Hasil", "Terbaik"], rows, cur)
         + '<p class="rtn">Δ negatif = tetangga lebih baik, langsung diterima. Kalau lebih buruk, diterima hanya bila r &lt; P (peluang Metropolis).</p></div>')


def _render_ga_hybrid_stage():
    pop = rd(RDIR / "population.csv")
    sel = rd(RDIR / "selection.csv")
    cross = rd(RDIR / "crossover.csv")
    mut = rd(RDIR / "mutation.csv")
    hi = rd(RDIR / "hybrid_integration.csv") if ALG == "Hybrid_GA_SA" else pd.DataFrame()
    sa_local = rd(RDIR / "sa_steps.csv") if ALG == "Hybrid_GA_SA" else pd.DataFrame()

    if pop.empty:
        st.info("Log generasi lengkap hanya disimpan untuk run seed 42, jadi kombinasi ini belum punya replay.")
        return

    if ALG == "Hybrid_GA_SA" and not hi.empty:
        _render_hybrid_sa_phase(hi, sa_local)

    gens = sorted(pop["generation"].astype(int).unique().tolist())
    best_by_g = pop.groupby("generation")["fitness"].min()
    diffs = best_by_g.diff().fillna(0)
    best_jump = int(diffs.idxmin()) if diffs.min() < 0 else (gens[1] if len(gens) > 1 else gens[0])

    g_key = f"gen_step_{RDIR.name}"
    if g_key not in st.session_state or st.session_state[g_key] not in gens:
        st.session_state[g_key] = gens[1] if len(gens) > 1 else gens[0]

    # Stepper Controls
    c1, c2, c3 = st.columns(3, vertical_alignment="center")
    idx = gens.index(st.session_state[g_key])
    c1.button("← Prev generation", disabled=(idx == 0), on_click=_set_state, args=(g_key, gens[max(0, idx - 1)]), key=f"gp_{RDIR.name}")
    c2.button("Next generation →", disabled=(idx == len(gens) - 1), on_click=_set_state, args=(g_key, gens[min(len(gens) - 1, idx + 1)]), key=f"gn_{RDIR.name}")
    c3.button(f"★ Biggest jump (gen {best_jump})", on_click=_set_state, args=(g_key, best_jump), key=f"gj_{RDIR.name}")
    gen = int(st.select_slider("Generation", options=gens, key=g_key))
    _gen_table(pop, cross, mut, gen)

    pg = pop[pop["generation"].astype(int) == gen].sort_values("fitness").reset_index(drop=True)
    best_now = pg.iloc[0]

    if gen == 0:
        html(
            f'<div class="card"><div class="card-h"><h3>Generasi 0 · Populasi awal ({len(pg)} kromosom)</h3>'
            f'<span>Fitness terbaik: {best_now["fitness"]:.5f} · {int(best_now["n_selected"])} bit aktif</span></div>'
            f'<p>Ini populasi awal sebelum evolusi dimulai. Klik <b>Next generation →</b> untuk melihat elitism, tournament selection, crossover, dan mutation bekerja.</p></div>'
        )
        render_hero_bit_grid(str(best_now["chromosome"]), NAMES, start=0, limit=min(40, len(NAMES)))
        return

    prev_pop = pop[pop["generation"].astype(int) == gen - 1].sort_values("fitness").reset_index(drop=True)
    prev_map = prev_pop.set_index("individual_id")
    sg = sel[sel["generation"].astype(int) == gen] if not sel.empty else pd.DataFrame()
    if sg.empty:
        st.info("Evolusi sudah berhenti sebelum menghasilkan anak baru pada generasi ini.")
        return

    # Pair selector & bit window slider
    col_p, col_w = st.columns([1.2, 1.8])
    with col_p:
        pair = st.selectbox(f"Pasangan induk (gen {gen})", sg["pair_id"].tolist(), key=f"pair_{RDIR.name}_{gen}")
    with col_w:
        max_start = max(0, len(NAMES) - 12)
        win_start = st.slider("Geser jendela bit", 0, max_start, 0, key=f"win_{RDIR.name}_{gen}") if max_start > 0 else 0

    sr = sg[sg["pair_id"] == pair].iloc[0]
    pair_num = int(str(pair).split("PAIR")[-1]) if "PAIR" in str(pair) else 1
    off_ids = [f"G{gen}_I{2 * pair_num}", f"G{gen}_I{2 * pair_num + 1}"]

    # Clean tabs for each operator step so the screen stays spacious & hero-focused
    tab_names = ["1 · Elitism dan tournament", "2 · Crossover", "3 · Mutation"]
    tabs = st.tabs(tab_names)

    # TAB 1: Elitism & Tournament Bracket
    with tabs[0]:
        top2 = prev_pop.head(2)
        if len(top2) >= 2:
            html(
                f'<div class="card"><div class="card-h"><h3>Elitism · 2 terbaik dari gen {gen - 1} lolos otomatis</h3>'
                f'<span>Disalin utuh tanpa mutasi agar solusi terbaik tidak hilang</span></div>'
                f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:.8rem">'
                f'<div class="tcard win"><div class="tid">ELITE #1 · {top2.iloc[0]["individual_id"]} → G{gen}_I0</div>'
                f'<div class="tfit">{top2.iloc[0]["fitness"]:.5f}</div>'
                f'<div class="tmeta">Akurasi val {top2.iloc[0]["accuracy"]*100:.1f}% · {int(top2.iloc[0]["n_selected"])} bit</div></div>'
                f'<div class="tcard win"><div class="tid">ELITE #2 · {top2.iloc[1]["individual_id"]} → G{gen}_I1</div>'
                f'<div class="tfit">{top2.iloc[1]["fitness"]:.5f}</div>'
                f'<div class="tmeta">Akurasi val {top2.iloc[1]["accuracy"]*100:.1f}% · {int(top2.iloc[1]["n_selected"])} bit</div></div>'
                f'</div></div>'
            )

        t1_ids = [f"G{gen - 1}_I{i}" for i in load_json_list(sr.get("tournament1"))]
        t2_ids = [f"G{gen - 1}_I{i}" for i in load_json_list(sr.get("tournament2"))]
        p1_id, p2_id = str(sr.get("parent1_id")), str(sr.get("parent2_id"))

        def _arena(ids, win_id):
            cards = []
            for cid in ids:
                if cid in prev_map.index:
                    r = prev_map.loc[cid]
                    w = (cid == win_id)
                    cards.append(
                        f'<div class="tcard {"win" if w else ""}"><div class="tid">{cid}</div>'
                        f'<div class="tfit">{float(r["fitness"]):.5f}</div>'
                        f'<div class="tmeta">{int(r["n_selected"])} bit<br>akurasi {float(r["accuracy"])*100:.1f}%</div>'
                        f'{"<div class=twtag>★ Menang</div>" if w else ""}</div>'
                    )
            return f'<div class="arena">{"".join(cards)}</div>'

        html(
            f'<div class="card"><div class="card-h"><h3>Tournament selection (3 peserta) · {pair}</h3>'
            f'<span>3 kandidat acak diadu, fitness terkecil menang jadi induk</span></div>'
            f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:1.1rem">'
            f'<div><div style="font-size:.8rem;font-weight:500;color:#030712;margin-bottom:.25rem">Arena induk 1 → {p1_id}</div>{_arena(t1_ids, p1_id)}</div>'
            f'<div><div style="font-size:.8rem;font-weight:500;color:#1F6F85;margin-bottom:.25rem">Arena induk 2 → {p2_id}</div>{_arena(t2_ids, p2_id)}</div>'
            f'</div></div>'
        )

    # TAB 2: BIG Uniform Crossover
    with tabs[1]:
        cg = cross[(cross["generation"].astype(int) == gen) & (cross["pair_id"] == pair)] if not cross.empty else pd.DataFrame()
        if not cg.empty:
            cr = cg.iloc[0]
            applied = str(cr["crossover_applied"]).lower() == "true"
            pts = load_json_list(cr.get("points"))
            html(
                f'<div class="card"><div class="card-h"><h3>Uniform crossover · {pair}</h3>'
                f'<span>pc = {float(cr.get("pc_used", 0)):.3f} · {len(pts)} bit bertukar · {"dilakukan" if applied else "disalin langsung"}</span></div>'
                f'<p>Posisi bertanda <b>⇅</b> saling bertukar antara <b style="color:#5B3FB0">induk 1 (ungu)</b> dan <b style="color:#1F6F85">induk 2 (teal)</b>, sehingga terbentuk kombinasi fitur baru. '
                f'<b>Cara kerjanya:</b> dengan peluang pc, komputer mengundi angka acak <b>r</b> (0–1) untuk tiap posisi bit. Kalau <b>r &lt; 0,5</b> bit ditukar, kalau tidak tetap. Baris <b>Angka acak r</b> di bawah menunjukkan angkanya.</p></div>'
            )
            render_big_crossover(str(cr["parent1"]), str(cr["parent2"]), str(cr["child1_pre_mutation"]), str(cr["child2_pre_mutation"]), pts, NAMES, win_start, width=12, rkey=f"{RDIR.name}|{gen}|{pair}|cx")

    # TAB 3: BIG Bit-Flip Mutation
    with tabs[2]:
        mg = mut[mut["generation"].astype(int) == gen] if not mut.empty else pd.DataFrame()
        if mg.empty:
            st.info("Tidak ada log mutation pada generasi ini.")
        else:
            mg_pair = mg[mg["offspring_id"].astype(str).str.contains(f"{pair}_", regex=False)]
            if mg_pair.empty:
                mg_pair = mg[mg["offspring_id"].astype(str).str.contains(str(pair), regex=False)]
            if mg_pair.empty:
                mg_pair = mg.head(2)

            pair_flips = sum(len(load_json_list(x)) for x in mg_pair["mutation_positions"])
            gen_flips = sum(len(load_json_list(x)) for x in mg["mutation_positions"])
            pm_now = float(mg_pair.iloc[0]["pm_used"]) if "pm_used" in mg_pair else 0.0

            # Find a pair in this generation that actually mutated (helpful when pm=0.01)
            mut_pairs = []
            for p_cand in sg["pair_id"].tolist():
                sub_mp = mg[mg["offspring_id"].astype(str).str.contains(f"{p_cand}_", regex=False)]
                if any(len(load_json_list(x)) > 0 for x in sub_mp["mutation_positions"]):
                    mut_pairs.append(p_cand)

            html(
                f'<div class="card"><div class="card-h"><h3>Mutation (balik bit) · {pair} (gen {gen})</h3>'
                f'<span>pm = {pm_now:.4f} · {pair_flips} bit dibalik pada pasangan ini · {gen_flips} total pada gen {gen}</span></div>'
                f'<p>Setiap bit memiliki peluang <code>pm</code> untuk dibalik (<b>0 → 1</b> menambah fitur, <b>1 → 0</b> menghapus fitur). Komputer mengundi angka acak <b>r</b> (0–1) untuk tiap bit: kalau <b>r &lt; pm</b> bit dibalik. Baris <b>Angka acak r</b> menunjukkan angkanya. '
                f'{"Pada pasangan ini tidak ada bit yang kena mutasi karena pm kecil — klik tombol di bawah untuk loncat ke pasangan yang bermutasi." if pair_flips == 0 and mut_pairs else "Sorotan hijau menandakan fitur ditambahkan, cokelat menandakan fitur dihapus."}</p></div>'
            )
            if pair_flips == 0 and mut_pairs and mut_pairs[0] != pair:
                st.button(
                    f"Loncat ke pasangan yang bermutasi ({mut_pairs[0]})",
                    on_click=_set_state, args=(f"pair_{RDIR.name}_{gen}", mut_pairs[0]),
                    key=f"jump_mut_{RDIR.name}_{gen}",
                )
            for _, mr in mg_pair.iterrows():
                fpts = [int(x) for x in load_json_list(mr.get("mutation_positions"))]
                bef_m, aft_m = str(mr["chromosome_before"]), str(mr["chromosome_after"])
                st_m = max(0, min(fpts[0] - 5, max(0, len(bef_m) - 12))) if fpts else win_start
                child_tag = str(mr["offspring_id"]).split("_")[-1]
                st.markdown(f"**Anak {child_tag}** (`{mr['offspring_id']}`) · `{len(fpts)} bit dibalik`")
                render_big_mutation(bef_m, aft_m, fpts, NAMES, st_m, width=12, lbl_a="Sebelum mutasi", lbl_b="Sesudah mutasi", pm=pm_now, rkey=f"{mr['offspring_id']}|mut")


def _render_sa_stage(sa: pd.DataFrame, prefix: str):
    if sa.empty:
        st.info("Log langkah SA tidak tersedia.")
        return
    iters = sa["iteration"].astype(int).tolist()
    best_it = int(sa.loc[sa["best_fitness_so_far"].idxmin(), "iteration"])
    worse_acc = sa[(sa["delta_fitness"] > 0) & (sa["accepted"].astype(str).str.lower() == "true")]
    worse_it = int(worse_acc.iloc[0]["iteration"]) if not worse_acc.empty else iters[0]

    s_key = f"sa_it_{prefix}"
    if s_key not in st.session_state or st.session_state[s_key] not in iters:
        st.session_state[s_key] = worse_it if not worse_acc.empty else best_it

    c1, c2, c3, c4 = st.columns(4)
    cur = iters.index(st.session_state[s_key])
    c1.button("← Prev", disabled=(cur == 0), on_click=_set_state, args=(s_key, iters[max(0, cur - 1)]), key=f"sp_{prefix}")
    c2.button("Next →", disabled=(cur == len(iters) - 1), on_click=_set_state, args=(s_key, iters[min(len(iters) - 1, cur + 1)]), key=f"sn_{prefix}")
    c3.button(f"★ Best (iter {best_it})", on_click=_set_state, args=(s_key, best_it), key=f"sb_{prefix}")
    c4.button("Buruk diterima", disabled=worse_acc.empty, on_click=_set_state, args=(s_key, worse_it), key=f"sw_{prefix}")

    it = int(st.select_slider("Iteration", options=iters, key=s_key, label_visibility="collapsed"))
    _sa_table(sa, it)
    r = sa[sa["iteration"].astype(int) == it].iloc[0]

    bit_i = int(r["neighbor_bit_index"])
    bef, neb = str(r["current_solution_before"]), str(r["neighbor_solution"])
    fname = feat_label(DS, NAMES[bit_i]) if bit_i < len(NAMES) else f"Bit #{bit_i}"
    f_cur, f_neb, delta = float(r["fitness_current"]), float(r["fitness_neighbor"]), float(r["delta_fitness"])
    temp, prob, rnd = float(r["temperature"]), float(r["acceptance_probability"]), float(r["random_number"])
    acc = str(r["accepted"]).lower() == "true"
    t0 = float(sa["temperature"].iloc[0])
    t_pct = min(100.0, max(2.0, (temp / max(t0, 1e-9)) * 100.0))

    st_txt = "DITERIMA (lebih baik)" if delta <= 0 else ("DITERIMA (lewat peluang Metropolis)" if acc else "DITOLAK")
    st_col = OK_C if delta <= 0 else (WARN_C if acc else BAD_C)

    # Big 1-Bit Flip Visualizer FIRST
    w_start = max(0, min(bit_i - 9, max(0, len(bef) - 12)))
    render_big_mutation(bef, neb, [bit_i], NAMES, w_start, width=12, lbl_a="Solusi saat ini", lbl_b="Tetangga", pm=1.0 / max(1, len(bef)), rkey=f"{prefix}|{it}|sa")

    # Metropolis & Temperature Decision Card
    html(
        f'<div class="card">'
        f'<div class="card-h"><h3>Iterasi {it} · Keputusan terima atau tolak</h3>'
        f'<span style="color:{st_col};font-weight:500">{st_txt}</span></div>'
        f'<p style="margin:.1rem 0 .8rem">Satu bit dipilih acak lalu dibalik (baris <b>Angka acak r</b> di atas menandai bit terpilih). Tetangga yang lebih buruk tetap diterima bila <b>r &lt; P</b>.</p>'
        f'<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem;margin-bottom:.75rem">'
        f'<div class="tcard" style="text-align:left"><div class="tid">Bit yang dibalik #{bit_i}</div>'
        f'<div class="tfit" style="font-size:.98rem">{fname}</div><div class="tmeta">{"0 → 1 ditambahkan" if (bit_i < len(neb) and neb[bit_i]=="1") else "1 → 0 dibuang"}</div></div>'
        f'<div class="tcard" style="text-align:left"><div class="tid">Perubahan fitness (Δ)</div>'
        f'<div class="tfit" style="font-size:.98rem">{f_cur:.5f} → {f_neb:.5f}</div><div class="tmeta">Δ = {delta:+.5f}</div></div>'
        f'<div class="tcard" style="text-align:left"><div class="tid">Suhu T</div>'
        f'<div class="tfit" style="font-size:.98rem">{temp:.3f} <span style="font-size:.76rem;color:{STEEL}">/ {t0:.0f}</span></div>'
        f'<div class="vtrack" style="margin-top:.3rem"><div class="vfill" style="width:{t_pct:.1f}%;background:linear-gradient(90deg,{PINK},{WARN_C})"></div></div></div>'
        f'</div>'
        f'<div style="display:flex;justify-content:space-between;font-size:.82rem;font-weight:500;color:{INK}">'
        f'<span>P(accept) = exp(−{DELTA_SCALE:g}·Δ / T) = {prob:.4f}</span>'
        f'<span>Angka acak r = {rnd:.4f} · asli dari log ({"r < P → terima" if (delta <= 0 or rnd < prob) else "r ≥ P → tolak"})</span></div>'
        f'<div class="gauge-bar"><div class="gauge-fill" style="width:{min(100, prob*100):.1f}%"></div>'
        f'<div class="gauge-pin" style="left:{min(100, rnd*100):.1f}%"></div></div>'
        f'</div>'
    )

    acc_mask = sa["accepted"].astype(str).str.lower() == "true"
    c_l, c_r = st.columns(2, gap="medium")
    with c_l:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sa["iteration"], y=sa["fitness_current"], mode="lines", name="Solusi saat ini", line=dict(color=BLUE, width=2.2)))
        fig.add_trace(go.Scatter(x=sa["iteration"], y=sa["best_fitness_so_far"], mode="lines", name="Terbaik sejauh ini", line=dict(color=INK, width=2.8)))
        fig.add_trace(go.Scatter(x=sa.loc[acc_mask, "iteration"], y=sa.loc[acc_mask, "fitness_neighbor"], mode="markers", name="Diterima", marker=dict(color=OK_C, size=6)))
        fig.add_trace(go.Scatter(x=sa.loc[~acc_mask, "iteration"], y=sa.loc[~acc_mask, "fitness_neighbor"], mode="markers", name="Ditolak", marker=dict(color=BAD_C, size=5, symbol="x")))
        fig.add_vline(x=it, line_dash="dash", line_color=LAV, line_width=2)
        fig.update_xaxes(title="Iterasi")
        fig.update_yaxes(title="Fitness (↓)")
        style_fig(fig, 310, "Jejak pencarian SA", f"Iterasi yang sedang dilihat: {it}")
        plot(fig)
    with c_r:
        fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.58, 0.42], vertical_spacing=0.1,
                             subplot_titles=("Peluang terima P vs angka acak r", "Pendinginan suhu (skala log)"))
        fig2.add_trace(go.Scatter(x=sa["iteration"], y=sa["acceptance_probability"], name="Peluang terima P", line=dict(color=LAV, width=2.4), fill="tozeroy", fillcolor="rgba(159,127,224,0.12)"), row=1, col=1)
        fig2.add_trace(go.Scatter(x=sa["iteration"], y=sa["random_number"], mode="markers", name="Angka acak r", marker=dict(size=5, color=np.where(acc_mask, OK_C, BAD_C))), row=1, col=1)
        fig2.add_trace(go.Scatter(x=sa["iteration"], y=sa["temperature"], name="T", line=dict(color=PINK, width=2.4), showlegend=False), row=2, col=1)
        fig2.add_vline(x=it, line_dash="dash", line_color=LAV, line_width=2)
        fig2.update_yaxes(type="log", row=2, col=1)
        fig2.update_xaxes(title="Iterasi", row=2, col=1)
        style_fig(fig2, 310, "Jadwal pendinginan dan aturan Metropolis")
        plot(fig2)



# ═════════════════════════════════════════════════════════════════════════════
# Ilustrasi dataset (SVG buatan sendiri, bukan dari data): memperlihatkan "apa" datanya
# ═════════════════════════════════════════════════════════════════════════════
import random as _rnd


def _wobble_path(cx, cy, r, irreg, seed, n=28):
    rg = _rnd.Random(seed)
    phase = [rg.uniform(0, 6.28) for _ in range(3)]
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        k = 1 + irreg * (0.55 * math.sin(3 * a + phase[0]) + 0.3 * math.sin(5 * a + phase[1]) + 0.25 * math.sin(7 * a + phase[2]))
        pts.append((cx + r * k * math.cos(a), cy + r * k * math.sin(a)))
    d = "M" + " L".join("%.1f,%.1f" % p for p in pts) + " Z"
    return d


def _sector(cx, cy, r0, r1, a0, a1):
    def pt(r, a):
        return cx + r * math.cos(a), cy + r * math.sin(a)
    x0, y0 = pt(r1, a0)
    x1, y1 = pt(r1, a1)
    x2, y2 = pt(r0, a1)
    x3, y3 = pt(r0, a0)
    large = 1 if (a1 - a0) > math.pi else 0
    return ("M%.1f,%.1f A%.1f,%.1f 0 %d 1 %.1f,%.1f L%.1f,%.1f A%.1f,%.1f 0 %d 0 %.1f,%.1f Z"
            % (x0, y0, r1, r1, large, x1, y1, x2, y2, r0, r0, large, x3, y3))


def _lerp_col(stops, t):
    t = max(0.0, min(1.0, t))
    n = len(stops) - 1
    i = min(int(t * n), n - 1)
    f = t * n - i
    a, b = stops[i], stops[i + 1]
    c = [int(a[k] + (b[k] - a[k]) * f) for k in range(3)]
    return "#%02x%02x%02x" % tuple(c)


def illu_wdbc() -> str:
    o = []
    o.append('<svg viewBox="0 0 640 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Ilustrasi inti sel jinak dan ganas">')
    o.append('<defs><radialGradient id="wf" cx="50%" cy="45%" r="60%"><stop offset="0" stop-color="#FFF1F5"/><stop offset="1" stop-color="#FBD5E2"/></radialGradient>'
             '<radialGradient id="nb" cx="40%" cy="35%" r="70%"><stop offset="0" stop-color="#D9C7FA"/><stop offset="1" stop-color="#6D4BD8"/></radialGradient>'
             '<radialGradient id="nm" cx="40%" cy="35%" r="70%"><stop offset="0" stop-color="#7C3AED"/><stop offset="1" stop-color="#3B1A8F"/></radialGradient></defs>')
    for px, label, sub, mal in [(165, "Benign", "bentuk bulat, ukuran seragam", False), (475, "Malignant", "bentuk tak beraturan, ukuran beragam", True)]:
        o.append('<circle cx="%d" cy="140" r="122" fill="url(#wf)" stroke="#fff" stroke-width="6"/>' % px)
        o.append('<circle cx="%d" cy="140" r="122" fill="none" stroke="#E5E7EB" stroke-width="1.5"/>' % px)
        if not mal:
            spots = [(-55, -45, 27), (28, -62, 25), (62, 6, 28), (-8, 18, 26), (-62, 48, 24), (30, 66, 26)]
        else:
            spots = [(-58, -40, 38), (40, -52, 30), (58, 30, 40), (-14, 28, 32), (-58, 62, 24), (24, 82, 20)]
        for i, (dx, dy, r) in enumerate(spots):
            cx, cy = px + dx, 140 + dy
            if mal:
                d = _wobble_path(cx, cy, r, 0.30, 11 + i)
                o.append('<path d="%s" fill="url(#nm)" stroke="#2A1070" stroke-width="2.2"/>' % d)
                for s in range(7):
                    rg = _rnd.Random(100 + i * 7 + s)
                    o.append('<circle cx="%.1f" cy="%.1f" r="1.8" fill="#C4B5FD" opacity=".7"/>' % (cx + rg.uniform(-r * .5, r * .5), cy + rg.uniform(-r * .5, r * .5)))
            else:
                o.append('<circle cx="%d" cy="%d" r="%d" fill="url(#nb)" stroke="#0E6B6E" stroke-width="1.6"/>' % (cx, cy, r))
                o.append('<circle cx="%d" cy="%d" r="4" fill="#0E6B6E" opacity=".55"/>' % (cx + 4, cy + 3))
        if not mal:
            # radius
            cx, cy, r = px + 62, 146, 28
            o.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#030712" stroke-width="2" stroke-dasharray="4 3"/>' % (cx, cy, cx + r, cy))
            o.append('<circle cx="%d" cy="%d" r="3.5" fill="#E5D6FF" stroke="#030712" stroke-width="1.5"/>' % (cx, cy))
            o.append('<rect x="%d" y="%d" width="64" height="22" rx="11" fill="#030712"/><text x="%d" y="%d" font-size="12" font-weight="500" fill="#E5D6FF" text-anchor="middle">radius</text>' % (px + 70, 96, px + 102, 111))
            o.append('<path d="M%d,%d L%d,%d" stroke="#030712" stroke-width="1.5"/>' % (px + 82, 118, px + 84, 143))
        else:
            o.append('<rect x="%d" y="%d" width="108" height="22" rx="11" fill="#030712"/><text x="%d" y="%d" font-size="12" font-weight="500" fill="#E5D6FF" text-anchor="middle">concavity</text>' % (px + 8, 36, px + 62, 51))
            o.append('<path d="M%d,%d L%d,%d" stroke="#030712" stroke-width="1.5"/>' % (px + 40, 58, px + 56, 112))
            o.append('<rect x="%d" y="%d" width="90" height="22" rx="11" fill="#030712"/><text x="%d" y="%d" font-size="12" font-weight="500" fill="#E5D6FF" text-anchor="middle">symmetry</text>' % (px - 118, 222, px - 73, 237))
            o.append('<path d="M%d,%d L%d,%d" stroke="#030712" stroke-width="1.5"/>' % (px - 66, 222, px - 52, 196))
        col = "#2A8FA8" if mal else "#8E6BE0"
        o.append('<circle cx="%d" cy="288" r="5" fill="%s"/>' % (px - 38 - (8 if mal else 0), col))
        o.append('<text x="%d" y="293" font-size="15" font-weight="500" fill="#030712">%s</text>' % (px - 28 - (8 if mal else 0), label))
        o.append('<text x="%d" y="313" font-size="12" fill="#4B5563" text-anchor="middle">%s</text>' % (px, sub))
    o.append('<text x="320" y="146" font-size="22" font-weight="500" fill="#9CA3AF" text-anchor="middle">vs</text>')
    o.append('</svg>')
    return "".join(o)


def illu_spectf() -> str:
    stops = [(30, 58, 138), (16, 185, 129), (253, 224, 71), (239, 68, 68)]
    rings = [(18, 52, 4), (58, 92, 8), (98, 132, 10)]   # (r0, r1, jumlah segmen) = 22 area (ROI)
    o = ['<svg viewBox="0 0 640 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Peta perfusi jantung saat istirahat dan saat beban">']
    for px, title, sub, defect in [(165, "Rest", "saat istirahat", False), (475, "Stress", "saat diberi beban", True)]:
        cx, cy = px, 150
        o.append('<circle cx="%d" cy="%d" r="140" fill="#F8F5F1"/>' % (cx, cy))
        rg = _rnd.Random(5 if not defect else 9)
        for (r0, r1, n) in rings:
            for s in range(n):
                a0 = -math.pi / 2 + 2 * math.pi * s / n + 0.012
                a1 = -math.pi / 2 + 2 * math.pi * (s + 1) / n - 0.012
                v = 0.78 + rg.uniform(-0.1, 0.1)
                mid = (a0 + a1) / 2
                if defect:
                    ang = (math.degrees(mid) + 90) % 360
                    if 20 < ang < 130 and r1 > 55:
                        v = 0.22 + rg.uniform(0, 0.12)
                    elif 130 <= ang < 175 and r1 > 55:
                        v = 0.45 + rg.uniform(0, 0.1)
                o.append('<path d="%s" fill="%s"/>' % (_sector(cx, cy, r0, r1, a0, a1), _lerp_col(stops, v)))
        o.append('<text x="%d" y="%d" font-size="15" font-weight="500" fill="#030712" text-anchor="middle">%s</text>' % (px, 316, title + " · " + sub))
        if defect:
            o.append('<rect x="%d" y="%d" width="118" height="24" rx="12" fill="#030712"/><text x="%d" y="%d" font-size="12" font-weight="500" fill="#E5D6FF" text-anchor="middle">aliran darah turun</text>' % (px + 18, 18, px + 77, 34))
            o.append('<path d="M%d,%d L%d,%d" stroke="#030712" stroke-width="1.6"/>' % (px + 60, 42, px + 74, 118))
        else:
            o.append('<rect x="%d" y="%d" width="118" height="24" rx="12" fill="#030712"/><text x="%d" y="%d" font-size="12" font-weight="500" fill="#E5D6FF" text-anchor="middle">1 area = 1 fitur</text>' % (px - 150, 18, px - 91, 34))
            o.append('<path d="M%d,%d L%d,%d" stroke="#030712" stroke-width="1.6"/>' % (px - 80, 42, px - 66, 82))
    o.append('<defs><linearGradient id="sg" x1="0" x2="1">' + "".join('<stop offset="%.2f" stop-color="%s"/>' % (i / 3, "#%02x%02x%02x" % c) for i, c in enumerate(stops)) + '</linearGradient></defs>')
    o.append('<rect x="250" y="146" width="140" height="10" rx="5" fill="url(#sg)"/>')
    o.append('<text x="250" y="174" font-size="11" fill="#4B5563">rendah</text><text x="390" y="174" font-size="11" fill="#4B5563" text-anchor="end">tinggi</text>')
    o.append('<text x="320" y="132" font-size="11" font-weight="500" fill="#030712" text-anchor="middle">aliran darah</text>')
    o.append('</svg>')
    return "".join(o)


def illu_leuk() -> str:
    o = ['<svg viewBox="0 0 640 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Ilustrasi DNA microarray dua pasien">']
    rows, cols = 9, 15
    for px, label, col_on, seed in [(20, "Pasien A · ALL", "#34D399", 3), (336, "Pasien B · AML", "#F472B6", 8)]:
        o.append('<rect x="%d" y="20" width="284" height="236" rx="22" fill="#030712"/>' % px)
        rg = _rnd.Random(seed)
        shared = _rnd.Random(1)
        for r in range(rows):
            for c in range(cols):
                base = shared.uniform(0.25, 0.7)
                special = c in (3, 4, 9, 10) and r in (1, 2, 3, 6, 7)
                v = base + (0.35 if special and seed == 3 else (-0.2 if special else 0)) + rg.uniform(-0.08, 0.08)
                v = max(0.08, min(1.0, v))
                x = px + 22 + c * 17.4
                y = 40 + r * 22
                o.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" opacity="%.2f"/>' % (x, y, 3.2 + 3.3 * v, col_on, 0.25 + 0.75 * v))
        o.append('<text x="%d" y="283" font-size="14" font-weight="500" fill="#030712">%s</text>' % (px + 2, label))
        o.append('<text x="%d" y="303" font-size="11.5" fill="#4B5563">tiap titik = 1 gen, makin terang makin aktif</text>' % (px + 2))
    o.append('<rect x="232" y="105" width="176" height="26" rx="13" fill="#E5D6FF"/><text x="320" y="123" font-size="12" font-weight="500" fill="#030712" text-anchor="middle">pola beberapa gen berbeda</text>')
    o.append('</svg>')
    return "".join(o)


ILLU = {"WDBC": illu_wdbc, "SPECTF": illu_spectf, "Leukemia": illu_leuk}

DS_FLOW = {
    "WDBC": [("Pasien", "Ada benjolan di payudara"), ("Biopsi jarum halus", "Sedikit sel diambil"), ("Foto mikroskop", "Gambar digital inti sel"),
             ("Software mengukur", "Radius, tekstur, kecekungan, dll."), ("30 angka", "Satu baris per pasien, label Benign atau Malignant")],
    "SPECTF": [("Pasien", "Dicurigai gangguan jantung"), ("Zat pelacak", "Disuntik, mengalir bersama darah"), ("Scan SPECT", "Saat istirahat dan saat diberi beban"),
               ("22 area jantung", "Intensitas tiap area diukur"), ("44 angka", "22 area × 2 kondisi, label Normal atau Abnormal")],
    "Leukemia": [("Pasien", "Sampel darah atau sumsum tulang"), ("Ekstrak RNA", "Mengambil jejak gen yang aktif"), ("Microarray chip", "Ribuan gen diperiksa sekaligus"),
                 ("Scanner", "Membaca terang tiap titik"), ("5.147 angka", "Satu angka per gen, label ALL atau AML")],
}


def flow_strip(ds: str) -> str:
    cells = "".join(f'<div class="fl"><span class="n">{i + 1}</span><b>{t}</b><span>{d}</span></div>' for i, (t, d) in enumerate(DS_FLOW[ds]))
    return f'<div class="flowrow">{cells}</div>'



# ═════════════════════════════════════════════════════════════════════════════
# Halaman: MULAI
# ═════════════════════════════════════════════════════════════════════════════
def _best_per_method() -> pd.DataFrame:
    rows = []
    for d in DATASETS:
        for a in ALG_KEYS:
            g = GROUPS[(GROUPS["dataset"] == d) & (GROUPS["algorithm"] == a)]
            if not g.empty:
                rows.append(best_row(g))
    return pd.DataFrame(rows)


def _best_by_scenario() -> pd.DataFrame:
    """Konfigurasi terbaik (fitness validasi terendah, rata-rata 5 seed) untuk tiap dataset, skenario, dan metode."""
    rows = []
    for d in DATASETS:
        for s_ in GROUPS["scenario"].unique():
            for a in ALG_KEYS:
                g = GROUPS[(GROUPS["dataset"] == d) & (GROUPS["scenario"] == s_) & (GROUPS["algorithm"] == a)]
                if not g.empty:
                    rows.append(best_row(g))
    return pd.DataFrame(rows)


def _baseline_acc(ds: str, k: int) -> float | None:
    bl = load_baseline()
    if bl.empty or "algorithm" not in bl.columns:
        return None
    b = bl[(bl["dataset"] == ds) & (bl["algorithm"] == "Baseline_AllFeatures") & (bl["k"] == k)]
    return float(b["accuracy"].mean()) if not b.empty else None


def _baseline_metric(ds: str, k: int, col: str) -> float | None:
    bl = load_baseline()
    if bl.empty or "algorithm" not in bl.columns or col not in bl.columns:
        return None
    b = bl[(bl["dataset"] == ds) & (bl["algorithm"] == "Baseline_AllFeatures") & (bl["k"] == k)]
    return float(b[col].mean()) if not b.empty else None


def _sd_span(v, scale: float = 100.0, dec: int = 1) -> str:
    try:
        v = float(v)
    except Exception:
        return ""
    if v != v:
        return ""
    return f' <span class="sdv">± {v * scale:.{dec}f}</span>'


def _f3(v) -> str:
    try:
        v = float(v)
    except Exception:
        return "—"
    return "—" if v != v else f"{v:.3f}"


def page_home():
    render_journey()
    n_ds = len(DATASETS)
    # Reduksi fitur rata-rata dari solusi terpilih (konfigurasi terbaik, rata-rata 5 seed) tiap dataset.
    try:
        _bt0 = _best_per_method()
        red = float(_bt0.sort_values(CRIT).groupby("dataset", as_index=False).head(1)["feature_reduction_pct"].mean())
    except Exception:
        red = 60.0
    red = max(5.0, min(red, 99.0))
    # Akurasi test rata-rata dari solusi terpilih (fitness validasi terbaik) tiap dataset. Bukan nilai maksimum satu run.
    try:
        _bt = _best_per_method()
        _w = _bt.sort_values(CRIT).groupby("dataset", as_index=False).head(1)
        top_acc = float(_w["accuracy"].mean()) * 100
    except Exception:
        top_acc = 95.0
    off = 326.7 * (1 - red / 100)
    bit_pat = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1]
    bits = "".join(f'<i class="{"on" if v else ""}" style="animation-delay:{(i * 0.37) % 3.6:.2f}s">{v}</i>' for i, v in enumerate(bit_pat))
    html(
        f'<div class="hero hero2"><div class="hl">'
        f'<div class="ey">Interactive Lab · Metaheuristic Feature Selection</div>'
        f'<h1>Find the features <em>that matter.</em></h1>'
        f'<p>Lihat bagaimana <b>Genetic Algorithm</b>, <b>Simulated Annealing</b>, dan <b>Hybrid GA–SA</b> memilih subset fitur terbaik '
        f'untuk klasifikasi KNN pada data medis. Semua angka berasal dari eksperimen sungguhan.</p>'
        f'<div class="hero-stats"><div><b>{n_ds}</b><span>datasets</span></div><div><b>3</b><span>methods</span></div>'
        f'<div><b>{N_RUNS:,}</b><span>experiment runs</span></div><div><b>5</b><span>seeds × 5 folds</span></div></div></div>'
        f'<div class="hr">'
        f'<div class="fc ring"><svg viewBox="0 0 120 120"><defs><linearGradient id="hg" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="#8E6BE0"/><stop offset=".5" stop-color="#030712"/><stop offset="1" stop-color="#2A8FA8"/></linearGradient></defs>'
        f'<circle cx="60" cy="60" r="52" fill="none" stroke="#F8F5F1" stroke-width="9"/>'
        f'<circle class="arc" cx="60" cy="60" r="52" fill="none" stroke="url(#hg)" stroke-width="9" stroke-linecap="round" transform="rotate(-90 60 60)" style="--off:{off:.1f}"/>'
        f'<g class="orb"><circle cx="60" cy="4" r="3" fill="#2A8FA8"/></g></svg>'
        f'<b>{red:.0f}%<small>removed</small></b><span>Features dropped on average</span></div>'
        f'<div class="fc pk"><small>Rata-rata akurasi test · solusi terpilih</small><b>{top_acc:.1f}%</b><i><u></u></i></div>'
        f'<div class="fc nv"><small>Experiments</small><b>{N_RUNS:,}</b><i><u></u></i></div>'
        f'<div class="fc bt">{bits}</div>'
        f'</div></div>'
    )

    # ── Jawaban singkat (untuk yang hanya ingin hasilnya) ──
    try:
        _bt2 = _best_per_method()
        _w2 = _bt2.sort_values(CRIT).groupby("dataset", as_index=False).head(1)
        _ws2 = _win_summary()
        _top_alg = _ws2['top']
        _bl = [_baseline_acc(r["dataset"], int(r["k"])) for _, r in _w2.iterrows()]
        _bl = [b for b in _bl if b is not None]
        _gain = (float(_w2["accuracy"].mean()) - sum(_bl) / len(_bl)) * 100 if len(_bl) == len(_w2) else None
        _rt = _bt2.groupby("algorithm")["runtime_seconds"].mean()
        _slow = (_rt["Hybrid_GA_SA"] / _rt["GA"]) if ("Hybrid_GA_SA" in _rt and "GA" in _rt and _rt["GA"] > 0) else None
        _t1 = (f'<div class="ans-t"><small>Fitness terendah</small><b>{ALG_SHORT[_top_alg]}</b>'
               f'<p>fitness terendah pada {_ws2["text"]}. Fitness memperhitungkan galat dan jumlah fitur, jadi akurasi tertinggi belum tentu pada metode ini.</p></div>')
        _t2 = (f'<div class="ans-t"><small>Fitur yang dibuang</small><b>{red:.0f}%</b>'
               f'<p>fitur dibuang rata-rata, dan akurasi test solusi terpilih rata-rata {top_acc:.1f}%'
               + (f' ({_gain:+.1f} poin dibanding KNN dengan semua fitur)' if _gain is not None else '') + '.</p></div>')
        _t3 = (f'<div class="ans-t"><small>Harga yang dibayar</small><b>{("%.1f×" % _slow) if _slow else "—"}</b>'
               f'<p>waktu Hybrid GA–SA dibanding GA. Hybrid lebih kuat di awal, tetapi jauh lebih lama.</p></div>')
        section("Quick Answer")
        html(f'<div class="ans-grid">{_t1}{_t2}{_t3}</div>')
        st.button("Lihat kesimpulan lengkap →", key="home_to_conclusion", on_click=_set_state, args=("nav", "conclusion"))
    except Exception:
        pass

    section("The Problem in One Minute", "Tiga ide yang cukup untuk memahami seluruh dashboard ini.")
    big = {d: DATASET_INFO[d]["features"] for d in DATASETS}
    dmax = max(big, key=big.get)
    digits = int(big[dmax] * math.log10(2)) + 1
    c1, c2, c3 = st.columns(3, gap="medium")
    for col, (ico, color, t, body) in zip((c1, c2, c3), [
        ("layers", BLUE, "Fitur terlalu banyak",
         "Data medis sering punya puluhan sampai ribuan kolom (<b>feature</b>). Tidak semuanya berguna: ada yang duplikat, ada yang hanya noise. "
         "Fitur berlebih membuat KNN lambat dan bisa salah menebak."),
        ("check", TURQ, "Seleksi fitur = packing koper",
         "Bayangkan koper kecil dan ribuan barang. Seleksi fitur memilih barang yang benar-benar dipakai. "
         "Pilihan itu ditulis sebagai daftar centang 0/1 yang disebut <b>chromosome</b>: 1 berarti fitur dibawa, 0 berarti ditinggal."),
        ("cpu", LAV, "Kombinasinya mustahil dicoba semua",
         f"Dengan 30 fitur ada sekitar 1 miliar kombinasi. Dengan {big[dmax]:,} fitur ({dmax}), jumlahnya punya sekitar <b>{digits:,} digit</b>. "
         "Karena itu dipakai <b>metaheuristic</b>: cara mencari yang cerdas tanpa mencoba semuanya."),
    ]):
        with col:
            html(f'<div class="card" style="height:100%"><div class="goal-ic" style="--c:{color};--bgc:{rgba(color, .1)};margin-bottom:.6rem">{SVG[ico]}</div>'
                 f'<div style="font-size:1.04rem;font-weight:500;color:{INK};margin-bottom:.4rem;line-height:1.35">{t}</div><p>{body}</p></div>')

    section("Istilah yang Akan Kamu Temui", "Sembilan kata kunci ini muncul berulang. Cukup kenali artinya sekali di sini.")
    _terms = [
        ("Fitur", "Satu kolom data, misalnya ukuran sel atau satu gen."),
        ("Kromosom / mask", "Daftar centang 0 dan 1. Angka 1 berarti fitur dipakai, 0 berarti dibuang."),
        ("Fitness", "Skor kualitas satu solusi. Makin <b>kecil</b> makin bagus (0,8 × error + 0,2 × porsi fitur)."),
        ("MICC", "Singkatan dari <i>Mutually Informed Correlation Coefficient</i>. Saringan awal: tiap fitur diberi skor, lalu hanya yang teratas diteruskan ke pencarian."),
        ("Validasi vs uji", "Validasi silang di dalam data latih (5 lipatan) dipakai memilih solusi saat mencari. Lipatan uji luar disimpan dan dipakai sekali di akhir, lalu 5 lipatan dirata-ratakan."),
        ("F1-macro dan ROC-AUC", "F1-macro: rata-rata F1 tiap kelas, adil walau kelas tidak seimbang. ROC-AUC: seberapa baik skor KNN memisahkan dua kelas (0,5 = acak, 1 = sempurna)."),
        ("k (tetangga)", "Berapa tetangga terdekat yang dilihat KNN sebelum memutuskan kelas."),
        ("Seed", "Angka awal pengacak. Hasil metode ini bisa berbeda tiap seed, jadi tiap kombinasi diulang dengan 5 seed."),
        ("Wrapper", "Menilai satu subset fitur dengan benar-benar melatih model KNN-nya, lalu melihat hasilnya."),
    ]
    html('<div class="gls-grid">' + "".join(f'<div class="gls-t"><b>{a}</b><span>{b}</span></div>' for a, b in _terms) + '</div>')

    try:
        _ns = SUMM["scenario"].nunique(); _nk = SUMM["k"].nunique(); _nsd = SUMM["seed"].nunique()
        _cfg = SUMM.groupby("algorithm")["config_id"].nunique()
        _cfg_sum = int(_cfg.sum())
        if n_ds * _ns * _nk * _nsd * _cfg_sum == N_COMBOS:
            _eq = (f'<span class="eq-c"><b>{n_ds}</b>dataset</span><i>×</i><span class="eq-c"><b>{_ns}</b>skenario fitur</span><i>×</i>'
                   f'<span class="eq-c"><b>{_nk}</b>nilai k</span><i>×</i>'
                   f'<span class="eq-c"><b>{_cfg_sum}</b>konfigurasi ({_cfg.get("GA", 0)} GA + {_cfg.get("SA", 0)} SA + {_cfg.get("Hybrid_GA_SA", 0)} Hybrid)</span><i>×</i>'
                   f'<span class="eq-c"><b>{_nsd}</b>seed</span><i>×</i><span class="eq-c"><b>{N_FOLDS}</b>lipatan uji</span><i>=</i><span class="eq-c tot"><b>{N_RUNS:,}</b>run</span>')
            section("Kenapa Ada Ribuan Run?", "Setiap metode punya banyak pengaturan, dan hasilnya acak. Supaya adil, semua kombinasi dicoba dan diulang.")
            html(f'<div class="card"><div class="eq-row">{_eq}</div>'
                 f'<p class="rtn" style="margin-top:.8rem!important">Skenario fitur = mencari di semua fitur atau setelah disaring MICC. '
                 f'Konfigurasi = kombinasi parameter tiap metode (populasi, peluang crossover, suhu, dan sebagainya). '
                 f'Pengulangan dengan {_nsd} seed dan {N_FOLDS} lipatan uji (validasi silang) memastikan hasil bukan kebetulan satu split atau satu kali acak.</p></div>')
    except Exception:
        pass

    section("Learning Roadmap", "Ikuti enam langkah ini berurutan. Tiap langkah singkat dan bisa kamu klik-klik sendiri.")
    route = [
        ("data", "Step 1", "Meet the Data", "Tiga dataset medis, arti tiap fiturnya, dan kenapa fitur perlu disaring.", TURQ),
        ("knn", "Step 2", "How KNN Works", "KNN menebak dari tetangga terdekat. Coba mainkan dan lihat kenapa fitur berlebih merugikan.", BLUE),
        ("meta", "Step 3", "Feature Selection", "GA, SA, dan Hybrid bekerja. Lihat bit demi bit bagaimana fitur dipilih.", LAV),
        ("results", "Step 4", "Results", "Siapa paling akurat, paling hemat fitur, dan paling cepat.", PINK),
        ("compare", "Step 5", "Compare", "Pilih metode, parameter, dan dataset yang ingin kamu adu.", AMBER),
        ("conclusion", "Step 6", "Key Takeaways", "Apa yang bisa disimpulkan dari seluruh eksperimen ini.", PRIMARY),
    ]
    for row_i in range(2):
        cols = st.columns(3, gap="medium")
        for j_, (pg, num, t, d, colr) in enumerate(route[row_i * 3:row_i * 3 + 3]):
            with cols[j_]:
                with st.container(key=f"route_{row_i * 3 + j_}"):
                    html(f'<span class="rt-n">{num}</span><div class="rt-t">{t}</div><div class="rt-d">{d}</div>')
                    st.button("Open →", key=f"route_btn_{row_i * 3 + j_}", width="stretch", on_click=_set_state, args=("nav", pg))

    section("Quick Results", "Hasil terbaik tiap metode pada tiap dataset. Dipilih dari fitness validasi, lalu diuji pada lipatan uji yang terpisah (rata-rata dan simpangan baku 5 lipatan).")
    bt = _best_per_method()
    if not bt.empty:
        blocks = []
        for d in DATASETS:
            sub = bt[bt["dataset"] == d]
            if sub.empty:
                continue
            n_orig = DATASET_INFO[d]["features"]
            win_fit = sub["fitness_validation"].min()
            base = _baseline_acc(d, int(sub.iloc[0]["k"]))
            base_f1 = _baseline_metric(d, int(sub.iloc[0]["k"]), "f1_macro")
            base_auc = _baseline_metric(d, int(sub.iloc[0]["k"]), "roc_auc")
            base_sd = _baseline_metric(d, int(sub.iloc[0]["k"]), "accuracy_sd")
            rws = []
            if base is not None:
                rws.append(
                    f'<div class="qr base"><div class="qm"><span class="qdot" style="background:#C4BDB2"></span><div><b>KNN semua fitur</b><small>pembanding</small></div></div>'
                    f'<div class="qv"><b>{base * 100:.1f}%</b>{_sd_span(base_sd)}<i><u style="width:{base * 100:.0f}%;background:#C4BDB2"></u></i></div>'
                    f'<div class="qv"><b>{("%.3f" % base_f1) if base_f1 is not None else "—"}</b><i><u style="width:{(base_f1 or 0) * 100:.0f}%;background:#C4BDB2"></u></i></div>'
                    f'<div class="qv"><b>{("%.3f" % base_auc) if base_auc is not None else "—"}</b><i><u style="width:{(base_auc or 0) * 100:.0f}%;background:#C4BDB2"></u></i></div>'
                    f'<div class="qs">—</div><div class="qs"><b>{n_orig:,}</b> dari {n_orig:,}<small>0% dibuang</small></div><div class="qs">—</div></div>')
            for _, r in sub.iterrows():
                a = r["algorithm"]
                win = abs(r["fitness_validation"] - win_fit) < 1e-12
                tag = '<em class="qwin">★ terpilih</em>' if win else ""
                c = "#030712" if win else "#B9B2A8"
                rws.append(
                    f'<div class="qr{" win" if win else ""}"><div class="qm"><span class="qdot" style="background:{c}"></span><div><b>{ALG_SHORT[a]}</b>{tag}</div></div>'
                    f'<div class="qv"><b>{r["accuracy"] * 100:.1f}%</b>{_sd_span(r.get("accuracy_fsd"))}<i><u style="width:{r["accuracy"] * 100:.0f}%;background:{c}"></u></i></div>'
                    f'<div class="qv"><b>{r["f1_macro"]:.3f}</b><i><u style="width:{r["f1_macro"] * 100:.0f}%;background:{c}"></u></i></div>'
                    f'<div class="qv"><b>{_f3(r.get("roc_auc"))}</b><i><u style="width:{(r.get("roc_auc") or 0) * 100:.0f}%;background:{c}"></u></i></div>'
                    f'<div class="qs"><b>{r["fitness_validation"]:.4f}</b></div>'
                    f'<div class="qs"><b>{r["n_selected"]:.0f}</b> dari {n_orig:,}<small>{r["feature_reduction_pct"]:.1f}% dibuang</small></div>'
                    f'<div class="qs"><b>{r["runtime_seconds"]:.1f} s</b></div></div>')
            blocks.append(
                f'<div class="qcard"><div class="qh"><div><b>{d}</b><span>{DS_EMOJI_FREE_TAG[d]}</span></div><em>{n_orig:,} fitur</em></div>'
                '<div class="qr qhd"><div>Metode</div><div>Akurasi test</div><div>F1-macro test</div><div>ROC-AUC test</div><div>Fitness validasi</div><div>Fitur dipakai</div><div>Waktu</div></div>'
                + "".join(rws) + '</div>')
        html('<div class="qwrap">' + "".join(blocks) + '</div>')
        _ex = ""
        for d in DATASETS:
            sub = bt[bt["dataset"] == d]
            if len(sub) < 2:
                continue
            wn = sub.loc[sub["fitness_validation"].idxmin()]
            ta = sub.loc[sub["accuracy"].idxmax()]
            if wn["algorithm"] != ta["algorithm"] and ta["accuracy"] - wn["accuracy"] > 1e-9:
                _ex = (f'<p class="why-ex"><b>Contoh di {d}:</b> {ALG_SHORT[wn["algorithm"]]} terpilih (akurasi {wn["accuracy"] * 100:.1f}%, '
                       f'{wn["n_selected"]:.0f} fitur) walau {ALG_SHORT[ta["algorithm"]]} akurasinya {ta["accuracy"] * 100:.1f}% '
                       f'(dengan {ta["n_selected"]:.0f} fitur). Skor fitness menimbang akurasi sekaligus jumlah fitur, dan dihitung pada data validasi.</p>')
                break
        html('<div class="card"><div class="card-h"><h3>Kenapa yang Terpilih Belum Tentu Akurasi Tertinggi?</h3><span>cara membaca tabel di atas</span></div>'
             '<div class="why3"><div><b>1</b><p>Pemenang dipilih dari <b>fitness validasi</b>, bukan dari akurasi test. Fitness makin <b>kecil</b> makin baik, kebalikan dari akurasi.</p></div>'
             '<div><b>2</b><p>Fitness menghargai <b>akurasi sekaligus fitur yang sedikit</b>. Akurasi sama dengan fitur lebih sedikit akan menang.</p></div>'
             '<div><b>3</b><p>Kolom akurasi, F1-macro, dan ROC-AUC adalah skor di <b>lipatan uji</b> (rata-rata 5 lipatan, ± simpangan baku), yang baru dipakai di akhir. Selisih yang lebih kecil dari simpangan baku sebaiknya dibaca sebagai hasil yang setara.</p></div></div>'
             + _ex + '</div>')

    section("Quick Tips")
    t1, t2, t3 = st.columns(3, gap="medium")
    for col, (t, d) in zip((t1, t2, t3), [
        ("Follow the Flow", "Menu di kiri berurutan dari 1 sampai 6. Kalau bingung, mulai dari Langkah 1 saja."),
        ("Click, Slide, Explore", "Hampir semua grafik dan pilihan bisa diubah. Tidak ada yang bisa merusak hasil, jadi bebas bereksperimen."),
        ("New Terms?", "Buka <b>Glossary</b> di menu kiri. Penjelasan istilah juga muncul di tiap langkah."),
    ]):
        with col:
            html(f'<div class="card" style="height:100%"><div style="font-weight:500;color:{INK};margin-bottom:.2rem">{t}</div><p>{d}</p></div>')


# ═════════════════════════════════════════════════════════════════════════════
# Halaman: DATA
# ═════════════════════════════════════════════════════════════════════════════
DS_SVG_BOX = {}


@st.cache_data(show_spinner=False)
def _asset_img_html(filename: str, fallback_svg: str, height_px: int = 128) -> str:
    p = ROOT / "assets" / filename
    if p.exists():
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return (f'<img src="data:image/jpeg;base64,{b64}" alt="Ilustrasi dataset" '
                f'style="width:100%;height:{height_px}px;object-fit:cover;border-radius:12px;display:block;border:1px solid {LINE}"/>')
    return fallback_svg


def _effect_bar(v: float, vmax: float, color: str) -> str:
    w = max(2.0, min(100.0, 100.0 * v / max(vmax, 1e-9)))
    return f'<div class="bar"><i style="width:{w:.0f}%;background:{color}"></i></div>'


def _class_name(ds: str, code) -> str:
    return DATASET_INFO[ds]["class_code_map"].get(int(code), str(code))


def _fg_hi_chip(ds: str, code) -> str:
    codes = sorted(DATASET_INFO[ds]["class_code_map"])
    try:
        col = CLASS_COLORS[codes.index(int(code)) % len(CLASS_COLORS)]
    except Exception:
        col = "#6B7280"
    return f'<span class="fgchip" style="--c:{col}">{_class_name(ds, code)}</span>'


def _fg_row(ds: str, label: str, r, vmax: float, color: str) -> str:
    if r is None:
        return f'<div class="fgr"><span class="fgl">{label}</span><span class="sub">—</span></div>'
    w = max(3.0, min(100.0, 100.0 * float(r["abs_d"]) / max(vmax, 1e-9)))
    return (f'<div class="fgr"><span class="fgl">{label}</span>'
            f'<div class="fgbar"><i style="width:{w:.0f}%;background:{color}"></i></div>'
            f'<b class="fgv">{r["abs_d"]:.2f}</b>{_fg_hi_chip(ds, r["higher_in"])}</div>')


def _render_feature_guide(ds: str):
    """Daftar fitur per dataset: jumlahnya ditulis jelas, lalu tiap fitur ditampilkan satu per satu."""
    col = DS_META[ds]["color"]

    def intro(title, sub, total, body, analogy="", note=""):
        an = f'<div class="analogy"><b>Analogi:</b> {analogy}</div>' if analogy else ""
        nt = f'<div class="small">{note}</div>' if note else ""
        html(f'<div class="fgintro" style="--c:{col}"><div class="card-h"><h3>{title}</h3><span>{sub}</span></div>'
             f'<div class="fgtot">Total: {total}</div><p>{body}</p>{an}{nt}</div>')

    def chips(items):
        return '<div class="fgfs">' + "".join(f'<span class="fgf"><i>{a}</i>{b}</span>' for a, b in items) + '</div>'

    if ds == "WDBC":
        intro("10 hal yang diukur dari inti sel", "tiap hal punya 3 versi", "30 fitur (10 ukuran × 3 versi)",
              "Dari foto mikroskop, komputer menandai tepi inti sel lalu mengukur bentuknya. Tiap ukuran dihitung dalam tiga versi: "
              + ", ".join(f"<b>{n}</b> ({d})" for _, n, d in WD_STATS) + ".")
        cards = []
        for i, (key, name, arti, analogi) in enumerate(WD_MEASURES):
            fs = chips([(f"Fitur {i + 1 + 10 * t}", WD_STATS[t][1].split(" ")[0]) for t in range(3)])
            cards.append(f'<div class="fgc" style="--c:{col}"><div class="fgh"><span class="fgn">{i + 1}</span><b>{name}</b></div>'
                         f'<p>{arti}</p><div class="fgan">{analogi}</div>{fs}</div>')
        html(f'<div class="fgd two">{"".join(cards)}</div>')

    elif ds == "SPECTF":
        intro("22 area jantung, masing-masing diukur dua kali", "22 area × 2 kondisi", "44 fitur (22 ROI × Rest dan Stress)",
              "<b>ROI</b> (Region of Interest) adalah satu area otot jantung pada citra pemindaian. <b>Rest</b> berarti pemindaian saat pasien beristirahat, "
              "<b>Stress</b> saat jantung diberi beban (olahraga atau obat). Nilai tiap fitur adalah intensitas pada area itu (skala 0 sampai 100): "
              "makin tinggi, makin banyak aliran darah yang terdeteksi.",
              "bandingkan aliran air di 22 pipa saat keran pelan (Rest) dan saat dibuka penuh (Stress). Pipa yang alirannya anjlok saat dibuka penuh mungkin tersumbat.",
              "Dataset ini tidak menyertakan nama anatomis tiap ROI, jadi kita menyebutnya ROI 1 sampai 22.")
        cards = []
        for roi in range(1, 23):
            fs = chips([(f"Fitur {2 * roi - 1}", "Rest"), (f"Fitur {2 * roi}", "Stress")])
            cards.append(f'<div class="fgc" style="--c:{col}"><div class="fgh"><span class="fgn">{roi}</span><b>ROI {roi}</b></div>{fs}</div>')
        html(f'<div class="fgd three">{"".join(cards)}</div>')

    else:  # Leukemia
        intro("5.147 fitur = 5.147 gen", "diukur serentak dengan DNA microarray", "5.147 fitur (1 fitur = 1 gen)",
              "Setiap gen punya tingkat aktivitas (<b>ekspresi</b>) di sel pasien. Chip <b>microarray</b> mengukur ribuan gen sekaligus, sehingga satu pasien menghasilkan ribuan angka. "
              "Setiap fitur di sini adalah ekspresi satu gen (atau probe), diberi nama <code>Attr_1</code> sampai <code>Attr_5147</code>.",
              "panel 5.147 lampu indikator. Pasien ALL dan AML punya pola lampu menyala yang berbeda, tetapi hanya segelintir lampu yang benar-benar menentukan. Sisanya hanya ramai-ramai.",
              "Penting: file ini hanya berisi nomor atribut, bukan nama gen, jadi dashboard tidak bisa menyebut fungsi biologis tiap gen. "
              "Rasio fitur terhadap sampel mencapai 71,5 : 1, sehingga tanpa seleksi fitur KNN mudah tertipu oleh noise.")
        html(f'<div class="fgc" style="--c:{col}"><div class="fgh"><b>Daftar fitur</b></div>'
             '<p>Karena jumlahnya ribuan, fitur tidak ditampilkan satu per satu. Semuanya hanya diberi nomor urut:</p>'
             + chips([("Fitur 1", "Attr_1"), ("Fitur 2", "Attr_2"), ("Fitur 3", "Attr_3"), ("…", "…"), ("Fitur 5.147", "Attr_5147")])
             + '</div>')


def page_data():
    page_header("Meet the Data",
                "Kita memakai tiga dataset medis yang ukurannya sangat berbeda. Sebelum menyeleksi fitur, kenali dulu isi datanya: apa yang diukur, apa yang ditebak, dan apa arti tiap kolomnya.")
    dataset_picker("dspage")
    html("""<style>
.dsfit{box-sizing:border-box;min-height:450px;margin-bottom:0!important;display:flex;flex-direction:column;justify-content:center}
.dsfit .kpis{grid-template-columns:repeat(4,minmax(0,1fr))!important;gap:.5rem!important}
[data-testid="stMain"]:has(.dsfit) [data-testid="stTabs"]{margin-top:1.1rem}
[data-testid="stMain"]:has(.dsfit) [role="tabpanel"]{padding-top:.2rem!important}
[data-testid="stMain"]:has(.dsfit) [role="tabpanel"] .sec-h{margin:.9rem 0 .6rem!important}
</style>""")
    info, meta = DATASET_INFO[DS], DS_META[DS]
    ratio = info["features"] / info["samples"]
    left, right = st.columns([1.2, 1], gap="medium")
    with left:
        html(f'<div class="illu dsfit">{ILLU[DS]()}<div class="small" style="margin-top:.4rem">{info["img_caption"]}</div></div>')
    with right:
        html(
            f'<div class="card dsfit"><div class="card-h"><h3 style="font-size:1.3rem">{info["title"]}</h3><span>{info["short_tag"]}</span></div>'
            f'<p style="font-size:1.02rem;color:{INK};font-weight:500">{meta["one_liner"]}</p>'
            f'<div class="kpis" style="grid-template-columns:repeat(4,1fr);margin:.7rem 0 .6rem">'
            f'<div class="kpi" style="--c:{meta["color"]};padding:.55rem .7rem"><div class="kpi-top">Sampel</div><div class="kpi-v" style="font-size:1.3rem">{info["samples"]:,}</div></div>'
            f'<div class="kpi" style="--c:{meta["color"]};padding:.55rem .7rem"><div class="kpi-top">Fitur</div><div class="kpi-v" style="font-size:1.3rem">{info["features"]:,}</div></div>'
            f'<div class="kpi" style="--c:{meta["color"]};padding:.55rem .7rem"><div class="kpi-top">Kelas</div><div class="kpi-v" style="font-size:1.3rem">{info["n_classes"]}</div></div>'
            f'<div class="kpi" style="--c:{meta["color"]};padding:.55rem .7rem"><div class="kpi-top">Fitur per sampel</div><div class="kpi-v" style="font-size:1.3rem">{ratio:.2f}</div></div></div>'
            f'<div class="small"><b>{meta["row"]}.</b> {meta["cols"]}.</div>'
            f'<div class="small" style="margin-top:.35rem"><b>Kelas:</b> {info["class_summary"]}</div></div>'
        )

    t_story, t_feat, t_data, t_why = st.tabs(["Story", "Feature Guide", "Data Explorer", "Why Select Features"])

    with t_story:
        html('<div class="sec-h" style="margin-top:.2rem"><h2 style="font-size:1.2rem">From the Real World to Numbers</h2></div>')
        html(flow_strip(DS))
        links = " · ".join(f'<a href="{u}" target="_blank" rel="noopener">{lbl} ↗</a>' for lbl, u in info["sources"])
        blocks = [
            ("1", "Latar belakang", info["background"], TURQ),
            ("2", "Apa yang ditebak", info["goal"], BLUE),
            ("3", "Dari dunia nyata menjadi angka", info["extraction"], LAV),
        ]
        for n, t, body, colr in blocks:
            html(f'<div class="card"><div style="display:flex;gap:.8rem;align-items:flex-start">'
                 f'<span class="pk-n" style="background:{colr};color:{WHITE if colr == BLUE else INK}">{n}</span><div><div style="font-weight:500;color:{INK};margin-bottom:.15rem">{t}</div><p>{body}</p></div></div></div>')
        html(f'<div class="analogy"><b>Analogi singkat:</b> {meta["analogy"]}</div>')
        html(f'<div class="small"><b>Sumber:</b> {info["source_label"]} · {links}<br><b>Catatan data:</b> {info["note_extra"]}</div>')

    with t_feat:
        _render_feature_guide(DS)

    with t_data:
        raw, target_col = load_raw_dataset(DS)
        split = load_prep_split(DS)
        c_l, c_r = st.columns([1, 1.5], gap="medium")
        with c_l:
            counts = None
            if not raw.empty and target_col:
                vc = raw[target_col].astype(str).value_counts()
                names_ = [info["classes"].get(k, k) for k in vc.index]
                counts = (names_, vc.values.tolist())
            elif split is not None:
                ytr_ = split[2]
                vals, cnt = np.unique(ytr_, return_counts=True)
                counts = ([_class_name(DS, v) for v in vals], cnt.tolist())
            if counts:
                fig_p = go.Figure(go.Pie(labels=counts[0], values=counts[1], hole=0.66, sort=False, textinfo="percent",
                                         textfont=dict(size=13, color=WHITE),
                                         marker=dict(colors=CLASS_COLORS[:len(counts[0])], line=dict(color=WHITE, width=3)),
                                         hovertemplate="<b>%{label}</b><br>%{value} sampel (%{percent})<extra></extra>"))
                fig_p.add_annotation(text=f"<b>{sum(counts[1])}</b><br><span style='font-size:12px'>sampel</span>", x=0.5, y=0.5, showarrow=False,
                                     font=dict(size=24, color=INK, family=FONT_UI))
                style_fig(fig_p, 320, "Berapa banyak data di tiap kelas?",
                          "Kalau satu kelas jauh lebih banyak, menebak kelas terbanyak saja sudah terlihat akurat. Karena itu kita juga memakai F1-macro.")
                fig_p.update_layout(legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"), margin=dict(l=10, r=10, t=10, b=30))
                plot(fig_p)
        with c_r:
            if split is not None:
                Xtr, _, ytr, _ = split
                pca = PCA(n_components=2, random_state=42)
                Z = pca.fit_transform(Xtr.to_numpy())
                fig_pca = go.Figure()
                for idx_c, cls_code in enumerate(sorted(np.unique(ytr).tolist())):
                    m = (ytr == cls_code)
                    fig_pca.add_trace(go.Scatter(
                        x=Z[m, 0], y=Z[m, 1], mode="markers", name=_class_name(DS, cls_code),
                        marker=dict(size=9, color=CLASS_COLORS[idx_c % 5], opacity=0.85, line=dict(width=1.2, color=WHITE)),
                        hovertemplate=f"<b>{_class_name(DS, cls_code)}</b><extra></extra>"))
                fig_pca.update_xaxes(title=f"Sumbu utama 1 ({pca.explained_variance_ratio_[0] * 100:.0f}% informasi)")
                fig_pca.update_yaxes(title=f"Sumbu utama 2 ({pca.explained_variance_ratio_[1] * 100:.0f}% informasi)")
                style_fig(fig_pca, 320, "Kalau semua fitur diperas jadi dua sumbu, apakah kelasnya terpisah?",
                          "Teknik <b>PCA</b> merangkum banyak fitur menjadi 2 sumbu. Makin terpisah dua warna, makin mudah dibedakan.")
                plot(fig_pca)

        if split is not None:
            Xtr, _, ytr, _ = split
            ef = feature_effect(DS)
            top_feats = ef.sort_values("abs_d", ascending=False)["feature"].head(12).tolist() if not ef.empty else list(Xtr.columns[:12])
            pick_f = st.selectbox("Lihat sebaran satu fitur (urut dari yang paling membedakan)", top_feats, key=f"eda_vf_{DS}",
                                  format_func=lambda f: f"{feat_label(DS, f)} · {f}")
            vals_all = Xtr[pick_f].to_numpy(dtype=float)
            lo, hi = float(np.percentile(vals_all, 1)) - 0.6, float(np.percentile(vals_all, 99)) + 0.6
            grid_x = np.linspace(lo, hi, 180)
            fig_kde = go.Figure()
            for idx_c, cls_code in enumerate(sorted(np.unique(ytr).tolist())):
                xv = vals_all[ytr == cls_code]
                if len(xv) < 2:
                    continue
                col_c = CLASS_COLORS[idx_c % 5]
                bw = max(0.18, 1.06 * float(np.std(xv) + 1e-6) * (len(xv) ** (-0.2)))
                dens = np.exp(-0.5 * ((grid_x[:, None] - xv[None, :]) / bw) ** 2).mean(axis=1) / (bw * math.sqrt(2 * math.pi))
                fig_kde.add_trace(go.Scatter(x=grid_x, y=dens, mode="lines", name=f"{_class_name(DS, cls_code)} (rata-rata {xv.mean():+.2f})",
                                             line=dict(color=col_c, width=3, shape="spline"), fill="tozeroy", fillcolor=rgba(col_c, 0.16)))
                fig_kde.add_vline(x=float(xv.mean()), line_dash="dot", line_color=col_c, line_width=1.6)
            fig_kde.update_xaxes(title="Nilai fitur (sudah distandarkan, 0 = rata-rata seluruh data)")
            fig_kde.update_yaxes(title="Kepadatan", showticklabels=False, showgrid=False)
            style_fig(fig_kde, 320, f"Sebaran {feat_label(DS, pick_f)} pada tiap kelas",
                      "Makin terpisah dua kurva, makin berguna fitur ini untuk membedakan kelas. Kurva yang menumpuk berarti fitur ini kurang membantu.")
            plot(fig_kde)

        if not raw.empty:
            with st.expander("Intip beberapa baris data mentah"):
                prev = raw.head(6).copy()
                show_cols = list(prev.columns[:6]) + ([target_col] if target_col not in prev.columns[:6] else [])
                prev = prev[show_cols].rename(columns={c: feat_label(DS, c) for c in show_cols if c != target_col})
                table(prev)
                st.caption(f"Hanya 6 kolom pertama yang ditampilkan dari {info['features']:,} fitur.")

    with t_why:
        mc = load_micc_ranking(DS)
        split = load_prep_split(DS)
        n_keep = MICC_KEEP[DS]
        why = {
            "WDBC": "Banyak fitur ukuran saling menempel (radius, perimeter, dan area hampir menyampaikan hal yang sama). Memilih satu wakil saja sudah cukup.",
            "SPECTF": "Area jantung yang bersebelahan saling berkorelasi, dan kelasnya tidak seimbang. Seleksi fitur membantu KNN fokus pada area yang benar-benar informatif.",
            "Leukemia": "Hanya 72 pasien tetapi 5.147 fitur. Dengan fitur sebanyak itu, KNN mudah tertipu oleh gen yang kebetulan tampak berbeda. Seleksi fitur adalah keharusan.",
        }[DS]
        col = meta["color"]
        n0 = int(info["features"])
        try:
            _bt = _best_per_method()
            _w = _bt[_bt["dataset"] == DS].sort_values(CRIT).iloc[0]
            n_fin = int(round(float(_w["n_selected"])))
            fin_alg = ALG_SHORT[_w["algorithm"]]
        except Exception:
            n_fin, fin_alg = None, ""
        html(f'<div class="why-hero" style="--c:{col}"><div class="why-ic">{SVG["bulb"]}</div>'
             f'<div><div class="why-t">Kenapa {DS} perlu seleksi fitur?</div><p>{why}</p></div></div>')
        # corong: fitur awal -> filter MICC -> solusi akhir
        stages = [("Fitur awal", n0, "semua kolom data", "#94A3B8"),
                  ("Setelah filter MICC", n_keep, "saringan cepat", col)]
        if n_fin is not None:
            stages.append((f"Solusi akhir ({fin_alg})", n_fin, "dipilih metaheuristic", PRIMARY if "PRIMARY" in globals() else "#030712"))
        fun = []
        for i, (lbl, n, sub, c) in enumerate(stages):
            w = max(4.0, 100.0 * n / n0) if i else 100.0
            pct = "" if i == 0 else f'<span class="why-pct">-{100 * (1 - n / n0):.1f}%</span>'
            fun.append(f'<div class="why-st"><div class="why-sh"><span>{lbl}</span><b>{n:,}</b>{pct}</div>'
                       f'<div class="why-bar"><i style="width:{w:.1f}%;background:{c}"></i></div><small>{sub}</small></div>')
        html(f'<div class="why-fun"><div class="card-h"><h3>Dari semua fitur sampai solusi akhir</h3><span>{ratio:.2f} fitur per sampel</span></div>{"".join(fun)}</div>')
        html('<div class="why-micc"><div class="why-mh"><b>MICC</b> (<i>Mutually Informed Correlation Coefficient</i>) adalah saringan awal yang menilai tiap fitur sebelum metaheuristic bekerja. '
             'Cara menghitungnya dijelaskan di halaman <b>3 · Feature Selection</b>.</div></div>')
        if not mc.empty:
            t10 = mc.head(10).copy()
            t10["Label"] = t10["feature_name"].map(lambda x: feat_label(DS, x))
            fig_mb = go.Figure(go.Bar(
                x=t10["micc_score"].iloc[::-1], y=t10["Label"].iloc[::-1], orientation="h",
                marker=dict(color=meta["color"], cornerradius=6),
                text=[f"{v:.3f}" for v in t10["micc_score"].iloc[::-1]], textposition="outside",
                textfont=dict(size=12, color=INK), hovertemplate="<b>%{y}</b><br>skor MICC: %{x:.4f}<extra></extra>"))
            fig_mb.update_xaxes(showgrid=False, showticklabels=False, range=[0, float(t10["micc_score"].max()) * 1.2])
            fig_mb.update_yaxes(showgrid=False)
            style_fig(fig_mb, 360, "10 fitur dengan skor MICC tertinggi", "Fitur-fitur ini hampir pasti lolos ke tahap metaheuristic.", legend=False)
            plot(fig_mb)
            # Plot relevansi vs redundansi: semua fitur ditampilkan, yang lolos filter diberi warna
            mp = mc.copy().reset_index(drop=True)
            mp["Status"] = np.where(np.arange(len(mp)) < n_keep, "Lolos filter", "Tersaring")
            mp["Label"] = mp["feature_name"].map(lambda x: feat_label(DS, x))
            small = len(mp) <= 60
            fig_sc = go.Figure()
            for st_lbl, col_st in [("Tersaring", "#B8C0D4"), ("Lolos filter", meta["color"])]:
                sub_s = mp[mp["Status"] == st_lbl]
                if sub_s.empty:
                    continue
                fig_sc.add_trace(go.Scatter(
                    x=sub_s["mean_abs_pcc"], y=sub_s["mi_score"], mode="markers", name=st_lbl,
                    marker=dict(size=(13 if small else 8) if st_lbl == "Lolos filter" else (11 if small else 6), color=col_st,
                                opacity=0.9 if st_lbl == "Lolos filter" else 0.55, line=dict(width=1, color=WHITE)),
                    customdata=sub_s[["Label"]].to_numpy(),
                    hovertemplate="<b>%{customdata[0]}</b><br>relevansi (MI): %{y:.4f}<br>redundansi (|PCC|): %{x:.4f}<extra></extra>"))
            xr = [float(mp["mean_abs_pcc"].min()), float(mp["mean_abs_pcc"].max())]
            yr = [0.0, float(mp["mi_score"].max())]
            fig_sc.update_xaxes(title="Redundansi: rata-rata |korelasi| dengan fitur lain (makin ke kiri makin baik)",
                                range=[max(0.0, xr[0] - 0.03), xr[1] + 0.03], gridcolor="#EFEAE3", zeroline=False)
            fig_sc.update_yaxes(title="Relevansi: mutual information (makin ke atas makin baik)",
                                range=[-0.01, yr[1] * 1.18], gridcolor="#EFEAE3", zeroline=False)
            fig_sc.add_annotation(xref="paper", yref="paper", x=0.01, y=0.99, showarrow=False, xanchor="left", yanchor="top",
                                  text="<b>Pojok kiri atas = ideal</b><br>relevan dan tidak mirip fitur lain",
                                  font=dict(size=12, color=INK), align="left", bgcolor="rgba(255,255,255,.85)", borderpad=4)
            style_fig(fig_sc, 460, "Relevansi vs redundansi tiap fitur",
                      f"Setiap titik adalah satu fitur. Berwarna = {n_keep:,} fitur yang lolos filter, abu-abu = tersaring.")
            plot(fig_sc, key=f"micc_scatter_{DS}")
            try:
                _pas, _ts = mp[mp["Status"] == "Lolos filter"], mp[mp["Status"] == "Tersaring"]
                if not _ts.empty:
                    meaning(f"Dari {len(mp):,} fitur, {len(_pas):,} lolos. Fitur yang lolos rata-rata lebih relevan (MI {_pas['mi_score'].mean():.3f} vs {_ts['mi_score'].mean():.3f}) "
                            f"dan sedikit lebih tidak redundan (|PCC| {_pas['mean_abs_pcc'].mean():.2f} vs {_ts['mean_abs_pcc'].mean():.2f}).")
            except Exception:
                pass



# ═════════════════════════════════════════════════════════════════════════════
# Halaman: KNN
# ═════════════════════════════════════════════════════════════════════════════
TOY_NAMES = ["A · jinak", "B · ganas"]
TOY_COL = [CLASS_COLORS[0], CLASS_COLORS[1]]


@st.cache_data(show_spinner=False)
def _toy_data():
    rng = np.random.default_rng(7)
    a = rng.normal([3.3, 3.7], [1.0, 1.0], size=(34, 2))
    b = rng.normal([6.7, 6.2], [1.05, 1.05], size=(34, 2))
    X = np.clip(np.vstack([a, b]), 0.3, 9.7)
    y = np.array([0] * 34 + [1] * 34)
    return X, y


@st.cache_data(show_spinner=False)
def _toy_regions(k: int):
    X, y = _toy_data()
    knn = KNeighborsClassifier(n_neighbors=k).fit(X, y)
    gx = np.linspace(0, 10, 70)
    gy = np.linspace(0, 10, 70)
    xx, yy = np.meshgrid(gx, gy)
    z = knn.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
    return gx, gy, z


KNN_PRESETS = {"Dekat kelompok A": (3.0, 3.4), "Di perbatasan": (5.1, 5.0), "Dekat kelompok B": (7.0, 6.6)}


def _knn_preset():
    sel = st.session_state.get("knn_preset")
    if sel in KNN_PRESETS:
        st.session_state["knn_qx"], st.session_state["knn_qy"] = KNN_PRESETS[sel]


def _knn_playground():
    X, y = _toy_data()
    st.session_state.setdefault("knn_qx", 5.1)
    st.session_state.setdefault("knn_qy", 5.0)
    steps = ["① New point", "② Measure distance", "③ Pick k nearest", "④ Vote"]
    step = st.pills("Langkah", steps, selection_mode="single", default=steps[0], key="knn_step", label_visibility="collapsed") or steps[0]
    s_i = steps.index(step) + 1

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        k = st.slider("k (jumlah tetangga)", 1, 15, 5, step=2, key="knn_toy_k")
    with c2:
        qx = st.slider("Posisi titik baru: kiri-kanan", 0.0, 10.0, step=0.1, key="knn_qx")
    with c3:
        qy = st.slider("Posisi titik baru: bawah-atas", 0.0, 10.0, step=0.1, key="knn_qy")
    p1, p2 = st.columns([2.2, 1], gap="medium", vertical_alignment="center")
    with p1:
        st.pills("Posisi contoh", list(KNN_PRESETS), selection_mode="single", key="knn_preset", on_change=_knn_preset)
    with p2:
        show_reg = st.toggle("Tampilkan daerah keputusan", value=False, key="knn_regions",
                             help="Warna latar menunjukkan prediksi KNN di setiap titik pada bidang.")

    q = np.array([qx, qy])
    d = np.linalg.norm(X - q, axis=1)
    order = np.argsort(d)
    nn = order[:k]
    votes = np.bincount(y[nn], minlength=2)
    pred = int(votes.argmax())

    def pred_at(kk):
        v = np.bincount(y[order[:kk]], minlength=2)
        return int(v.argmax())

    fig = go.Figure()
    if show_reg:
        gx, gy, z = _toy_regions(k)
        fig.add_trace(go.Heatmap(x=gx, y=gy, z=z, showscale=False, hoverinfo="skip", zsmooth=False,
                                 colorscale=[[0, rgba(TOY_COL[0], .20)], [0.5, "rgba(255,255,255,0)"], [1, rgba(TOY_COL[1], .20)]], zmin=0, zmax=1))
    if s_i >= 2:
        xs, ys = [], []
        for i in range(len(X)):
            xs += [qx, X[i, 0], None]
            ys += [qy, X[i, 1], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#D1D5DB", width=1), hoverinfo="skip", showlegend=False))
    for c in (0, 1):
        m = y == c
        fig.add_trace(go.Scatter(x=X[m, 0], y=X[m, 1], mode="markers", name=TOY_NAMES[c],
                                 marker=dict(size=11, color=TOY_COL[c], line=dict(width=1.5, color=WHITE)),
                                 hovertemplate=f"<b>{TOY_NAMES[c]}</b><extra></extra>"))
    if s_i >= 3:
        for r, ni in enumerate(nn, 1):
            fig.add_trace(go.Scatter(x=[qx, X[ni, 0]], y=[qy, X[ni, 1]], mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=TOY_COL[int(y[ni])], width=3)))
        fig.add_trace(go.Scatter(
            x=X[nn, 0], y=X[nn, 1], mode="markers+text", name=f"{k} tetangga terdekat",
            text=[str(r) for r in range(1, k + 1)], textposition="top center", textfont=dict(size=12, color=INK),
            marker=dict(size=17, color="rgba(0,0,0,0)", line=dict(width=2.6, color=INK)),
            hovertemplate="Tetangga #%{text}<extra></extra>"))
        rad = float(d[nn].max())
        th = np.linspace(0, 2 * np.pi, 120)
        fig.add_trace(go.Scatter(x=qx + rad * np.cos(th), y=qy + rad * np.sin(th), mode="lines", name="Jangkauan tetangga", hoverinfo="skip",
                                 line=dict(color=PRIMARY, width=1.8, dash="dash"), fill="toself", fillcolor="rgba(79,70,229,0.05)"))
    star_col = TOY_COL[pred] if s_i >= 4 else AMBER_MK
    fig.add_trace(go.Scatter(x=[qx], y=[qy], mode="markers+text", name="Titik baru",
                             text=[("  " + TOY_NAMES[pred]) if s_i >= 4 else "  ?"], textposition="middle right",
                             textfont=dict(size=14, color=INK),
                             marker=dict(symbol="star", size=26, color=star_col, line=dict(width=2, color=INK))))
    fig.update_xaxes(range=[0, 10], title="Fitur 1 (misalnya ukuran sel)", showgrid=True, gridcolor="#F1F3F8", zeroline=False)
    fig.update_yaxes(range=[0, 10], title="Fitur 2 (misalnya kekasaran tepi)", scaleanchor="x", scaleratio=1)
    style_fig(fig, 400, "Playground KNN", "Geser bintang, ubah k, dan pindah antar langkah.")

    left, right = st.columns([1.5, 1], gap="medium")
    with left:
        plot(fig, key="knn_toy_plot")
    with right:
        if s_i == 1:
            body = (f'<p>Ada satu titik baru (bintang) yang kelasnya <b>belum diketahui</b>. Sekitarnya ada {len(X)} titik yang kelasnya sudah diketahui: '
                    f'<b style="color:{ALG_TEXT["SA"]}">kelompok A</b> dan <b style="color:{ALG_TEXT["Hybrid_GA_SA"]}">kelompok B</b>.</p>'
                    f'<div class="analogy"><b>Tebak dulu:</b> menurutmu bintang ini masuk A atau B? Lanjut ke langkah ② untuk melihat bagaimana KNN memutuskan.</div>')
            head = "Langkah ①: ada titik baru"
        elif s_i == 2:
            body = ('<p>KNN mengukur <b>jarak</b> dari bintang ke <b>setiap</b> titik berlabel. Garis abu-abu adalah semua jarak itu.</p>'
                    '<div class="small">Rumus jarak Euclidean (garis lurus): <code>d = √((x₁−x₂)² + (y₁−y₂)²)</code>. '
                    'Kalau fiturnya banyak, rumus yang sama dipakai dengan menambah suku di dalam akar.</div>')
            head = "Langkah ②: ukur jarak ke semua titik"
        elif s_i == 3:
            rows = "".join(f'<tr><td>{r}</td><td><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:{TOY_COL[int(y[ni])]};margin-right:.4rem"></span>{TOY_NAMES[int(y[ni])]}</td><td>{d[ni]:.2f}</td></tr>'
                           for r, ni in enumerate(nn, 1))
            body = (f'<p>Dari semua jarak itu, KNN hanya mengambil <b>{k}</b> titik yang paling dekat. Merekalah <b>tetangga terdekat</b> (nearest neighbors).</p>'
                    f'<div style="overflow-x:auto"><table class="ftbl"><thead><tr><th>Urutan</th><th>Kelas</th><th>Jarak</th></tr></thead><tbody>{rows}</tbody></table></div>')
            head = f"Langkah ③: ambil {k} tetangga terdekat"
        else:
            bars = "".join(
                f'<div class="vrow"><div class="vtop"><span>{TOY_NAMES[c]}</span><span>{votes[c]} dari {k} suara</span></div>'
                f'<div class="vtrack"><div class="vfill" style="width:{votes[c] / k * 100:.0f}%;background:{TOY_COL[c]}"></div></div></div>' for c in (0, 1))
            p1, p15 = pred_at(1), pred_at(15)
            if p1 != p15:
                insight = (f'Menariknya, dengan <b>k = 1</b> bintang ini ditebak <b>{TOY_NAMES[p1]}</b>, tetapi dengan <b>k = 15</b> ditebak <b>{TOY_NAMES[p15]}</b>. '
                           'k kecil peka terhadap titik tunggal (termasuk noise), k besar lebih stabil tetapi bisa mengabaikan pola lokal.')
            else:
                insight = (f'Di posisi ini, k kecil maupun besar sama-sama menebak <b>{TOY_NAMES[p1]}</b>. '
                           'Coba pindahkan bintang ke dekat perbatasan untuk melihat k mengubah hasil.')
            body = (f'<p>Tiap tetangga memberi satu suara untuk kelasnya. <b>Suara terbanyak menang</b>.</p>{bars}'
                    f'<div class="tcard win" style="margin:.8rem 0"><div class="tmeta">Prediksi KNN (k = {k})</div><div class="tfit" style="color:{TOY_COL[pred]}">{TOY_NAMES[pred]}</div></div>'
                    f'<div class="small">{insight}</div>')
            head = "Langkah ④: voting"
        html(f'<div class="card" style="min-height:400px"><div class="card-h"><h3>{head}</h3></div>{body}</div>')


@st.cache_data(show_spinner=False)
def _noise_curve():
    Ns = [0, 1, 2, 5, 10, 20, 40, 80, 160]
    out = []
    n_samples = 240
    y = np.r_[np.zeros(n_samples // 2), np.ones(n_samples // 2)].astype(int)
    for n in Ns:
        accs = []
        for sd in range(8):
            rng = np.random.default_rng(100 + sd)
            Xi = rng.normal(0, 1, (n_samples, 2)) + np.where(y[:, None] == 0, [-1.1, -0.8], [1.1, 0.8])
            X = np.hstack([Xi, rng.normal(0, 1, (n_samples, n))]) if n else Xi
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=sd, stratify=y)
            accs.append(accuracy_score(yte, KNeighborsClassifier(5).fit(Xtr, ytr).predict(Xte)))
        out.append((n, float(np.mean(accs)), float(np.std(accs))))
    return out


def _noise_lab():
    res = _noise_curve()
    Ns = [r[0] for r in res]
    n_sel = st.select_slider("Berapa banyak fitur noise (tidak berguna) yang ditambahkan?", options=Ns, value=40, key="noise_n")
    cur = next(r for r in res if r[0] == n_sel)
    base = res[0][1]
    xs = list(range(len(Ns)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[(r[1] + r[2]) * 100 for r in res], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=[(r[1] - r[2]) * 100 for r in res], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(79,70,229,0.12)", name="Sebaran antar percobaan", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=[r[1] * 100 for r in res], mode="lines+markers", name="Akurasi KNN",
                             line=dict(color=PRIMARY, width=3.2), marker=dict(size=9, color=PRIMARY, line=dict(width=2, color=WHITE)),
                             hovertemplate="%{customdata} fitur noise<br>akurasi %{y:.1f}%<extra></extra>", customdata=Ns))
    i = Ns.index(n_sel)
    fig.add_trace(go.Scatter(x=[i], y=[cur[1] * 100], mode="markers", name="Pilihanmu",
                             marker=dict(size=20, color=AMBER_MK, line=dict(width=3, color=INK), symbol="diamond")))
    fig.add_hline(y=base * 100, line_dash="dash", line_color=OK_C, line_width=2,
                  annotation_text=f"Hanya 2 fitur berguna: {base * 100:.0f}%", annotation_position="top right",
                  annotation_font=dict(color=OK_C, size=13))
    fig.update_xaxes(tickvals=xs, ticktext=[str(n) for n in Ns], title="Jumlah fitur noise yang ditambahkan")
    fig.update_yaxes(title="Akurasi pada data uji (%)", range=[45, 100])
    style_fig(fig, 360, "Makin banyak fitur tidak berguna, makin sering KNN tertipu",
              "Data mainan: 2 fitur benar-benar membedakan kelas, sisanya angka acak. Setiap titik adalah rata-rata 8 percobaan.")
    c1, c2 = st.columns([1.7, 1], gap="medium")
    with c1:
        plot(fig, key="noise_plot")
    with c2:
        drop = (base - cur[1]) * 100
        html(f'<div class="card" style="min-height:360px"><div class="card-h"><h3>The Result</h3></div>'
             f'<div class="kpi-v" style="font-size:2.3rem">{cur[1] * 100:.0f}%</div>'
             f'<div class="kpi-s">akurasi dengan <b>{n_sel}</b> fitur noise</div>'
             f'<p style="margin-top:.8rem">{"Tidak ada noise sama sekali, ini batas atas pada data mainan ini." if n_sel == 0 else f"Turun <b>{drop:.0f} poin</b> dibanding {base * 100:.0f}% saat hanya ada 2 fitur berguna."}</p>'
             f'<div class="analogy" style="margin-top:.8rem"><b>Kenapa?</b> KNN menghitung jarak dari <i>semua</i> fitur. Fitur noise ikut menambah jarak secara acak, '
             f'sehingga tetangga yang benar-benar mirip jadi terlihat jauh. Seleksi fitur membuang noise itu.</div></div>')


def _knn_real():
    split = load_prep_split(DS)
    if split is None:
        st.warning("File hasil preprocessing (results/preprocessing) tidak ditemukan, jadi bagian ini tidak bisa ditampilkan.")
        return
    Xtr, Xte, ytr, yte = split
    sel_feats = [f for f in SEL_FEATS if f in Xtr.columns] or list(Xtr.columns[:min(10, len(Xtr.columns))])
    cmap = DATASET_INFO[DS]["class_code_map"]
    cls_vals = sorted(np.unique(ytr).tolist())
    cls_col_map = {c: CLASS_COLORS[i % 5] for i, c in enumerate(cls_vals)}
    html(f'<div class="small" style="margin:.1rem 0 .5rem">KNN memakai <b>{len(sel_feats):,}</b> fitur terpilih oleh <b>{ALG_SHORT[ALG]}</b> '
         f'({cfg_name(CFG)}, k = {KVAL}, seed {int(ROW["seed"])}). Ubah metode atau parameter di Langkah 3 atau 4.</div>')

    c1, c2, c3 = st.columns([1.3, 1.5, 1.0], gap="medium")
    with c1:
        s_idx = st.slider(f"Pilih satu pasien dari data uji (0 sampai {len(Xte) - 1})", 0, len(Xte) - 1, 0, key=f"knn_s_{DS}")
    with c2:
        proj_mode = st.radio("Cara menampilkan di 2D", ["PCA (ringkasan fitur terpilih)", "Dua fitur terpilih teratas"], horizontal=True, key=f"knn_p_{DS}")
    with c3:
        k_sim = st.slider("Coba nilai k", 1, min(15, len(Xtr)), int(KVAL), step=2, key=f"knn_k_{DS}_{KVAL}")

    nn = NearestNeighbors(n_neighbors=k_sim, metric="euclidean").fit(Xtr[sel_feats].to_numpy())
    q_vec = Xte[sel_feats].iloc[[s_idx]].to_numpy()
    dists, nbr_idxs = nn.kneighbors(q_vec)
    dists, nbr_idxs = dists[0], nbr_idxs[0]
    nbr_labels = ytr[nbr_idxs]
    true_lbl = int(yte[s_idx])
    counts = {c: int((nbr_labels == c).sum()) for c in cls_vals}
    pred_lbl = max(counts, key=lambda c: counts[c])
    ok = (pred_lbl == true_lbl)

    if proj_mode.startswith("PCA") and len(sel_feats) >= 2:
        pca = PCA(n_components=2, random_state=42)
        Ztr = pca.fit_transform(Xtr[sel_feats].to_numpy())
        Zq = pca.transform(q_vec)[0]
        ax_x, ax_y = f"Sumbu utama 1 ({pca.explained_variance_ratio_[0] * 100:.0f}%)", f"Sumbu utama 2 ({pca.explained_variance_ratio_[1] * 100:.0f}%)"
    else:
        f1_n, f2_n = sel_feats[0], (sel_feats[1] if len(sel_feats) > 1 else sel_feats[0])
        Ztr, Zq = Xtr[[f1_n, f2_n]].to_numpy(), Xte[[f1_n, f2_n]].iloc[s_idx].to_numpy()
        ax_x, ax_y = feat_label(DS, f1_n), feat_label(DS, f2_n)

    col_p, col_v = st.columns([1.55, 1.0], gap="medium")
    with col_p:
        fig = go.Figure()
        for c in cls_vals:
            m = (ytr == c)
            fig.add_trace(go.Scatter(x=Ztr[m, 0], y=Ztr[m, 1], mode="markers", name=f"Data latih · {cmap.get(c, c)}",
                                     marker=dict(size=8, color=cls_col_map[c], opacity=0.5, line=dict(width=1, color=WHITE))))
        for ni in nbr_idxs:
            fig.add_trace(go.Scatter(x=[Zq[0], Ztr[ni, 0]], y=[Zq[1], Ztr[ni, 1]], mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=cls_col_map[int(ytr[ni])], width=2.2)))
        fig.add_trace(go.Scatter(
            x=Ztr[nbr_idxs, 0], y=Ztr[nbr_idxs, 1], mode="markers+text", name=f"{k_sim} tetangga terdekat",
            text=[str(r) for r in range(1, k_sim + 1)], textposition="top center", textfont=dict(size=11, color=INK),
            marker=dict(size=14, color="rgba(0,0,0,0)", line=dict(width=2.4, color=INK)),
            customdata=np.column_stack([nbr_idxs, dists, [cmap.get(int(ytr[i]), str(ytr[i])) for i in nbr_idxs]]),
            hovertemplate="Data latih #%{customdata[0]}<br>Kelas: %{customdata[2]}<br>Jarak: %{customdata[1]:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[Zq[0]], y=[Zq[1]], mode="markers", name=f"Pasien uji #{s_idx}",
                                 marker=dict(symbol="star", size=22, color=AMBER_MK, line=dict(width=2, color=INK))))
        fig.update_xaxes(title=ax_x)
        fig.update_yaxes(title=ax_y)
        style_fig(fig, 330, f"Tetangga terdekat untuk pasien uji #{s_idx}",
                  f"Jarak dihitung pada {len(sel_feats):,} fitur terpilih. Gambar 2D hanya proyeksi, jarak sebenarnya ada di tabel.")
        plot(fig)

    with col_v:
        vbars = "".join(
            f'<div class="vrow"><div class="vtop"><span>{cmap.get(c, c)}</span><span>{counts[c]} dari {k_sim} suara</span></div>'
            f'<div class="vtrack"><div class="vfill" style="width:{counts[c] / k_sim * 100:.1f}%;background:{cls_col_map[c]}"></div></div></div>' for c in cls_vals)
        nbr_rows = "".join(
            f'<tr><td>{r}</td><td>{cmap.get(int(nl), str(nl))}</td><td style="text-align:right;font-family:var(--mono)">{dv:.3f}</td></tr>'
            for r, (nl, dv) in enumerate(zip(nbr_labels, dists), 1))
        verdict = (f'<span style="color:{OK_C};font-weight:500">Tebakan benar</span>' if ok else f'<span style="color:{BAD_C};font-weight:500">Tebakan salah</span>')
        html('<style>.vcmp{padding:.8rem 1rem!important}.vcmp .card-h{margin-bottom:.3rem}.vcmp .card-h h3{font-size:1rem}'
             '.vcmp .vrow{margin:.3rem 0}.vcmp .tcard{padding:.35rem .6rem}.vcmp .tcard .tfit{font-size:.95rem!important;margin:.05rem 0}'
             '.vcmp .ftbl th{padding:.25rem .5rem;font-size:.76rem}.vcmp .ftbl td{padding:.22rem .5rem;font-size:.8rem;line-height:1.25}</style>')
        html(f'<div class="card vcmp"><div class="card-h"><h3>Voting Result (k = {k_sim})</h3><span>{verdict}</span></div>{vbars}'
             f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:.5rem;margin:.5rem 0">'
             f'<div class="tcard"><div class="tmeta">Prediksi KNN</div><div class="tfit" style="font-size:1.05rem">{cmap.get(pred_lbl, pred_lbl)}</div></div>'
             f'<div class="tcard"><div class="tmeta">Kelas sebenarnya</div><div class="tfit" style="font-size:1.05rem">{cmap.get(true_lbl, true_lbl)}</div></div></div>'
             f'<div style="overflow:auto;max-height:110px"><table class="ftbl"><thead><tr><th>Urutan</th><th>Kelas</th><th style="text-align:right">Jarak</th></tr></thead><tbody>{nbr_rows}</tbody></table></div></div>')

    knn_sel = KNeighborsClassifier(n_neighbors=KVAL).fit(Xtr[sel_feats], ytr)
    pr_sel = knn_sel.predict(Xte[sel_feats])
    acc_sel, f1_sel = accuracy_score(yte, pr_sel), f1_score(yte, pr_sel, average="macro")
    knn_full = KNeighborsClassifier(n_neighbors=KVAL).fit(Xtr, ytr)
    pr_full = knn_full.predict(Xte)
    acc_full, f1_full = accuracy_score(yte, pr_full), f1_score(yte, pr_full, average="macro")

    section("Does Feature Selection Help KNN?", "Perbandingan KNN yang sama (k yang sama) dengan semua fitur lawan fitur terpilih, diuji pada data uji.")
    c_l, c_r = st.columns(2, gap="medium")
    with c_l:
        g_html = score_bars([
            ("layers", f"Semua fitur ({Xtr.shape[1]:,})", f"Akurasi {acc_full * 100:.2f}% · F1 {f1_full:.3f}", f"{acc_full * 100:.1f}%", acc_full * 100, "#64748B"),
            ("zap", f"Fitur terpilih ({len(sel_feats)})", f"Akurasi {acc_sel * 100:.2f}% · F1 {f1_sel:.3f}", f"{acc_sel * 100:.1f}%", acc_sel * 100, PRIMARY),
        ])
        diff = (acc_sel - acc_full) * 100
        msg = (f"Fitur terpilih <b>{'lebih akurat' if diff > 0 else 'setara'}</b> ({diff:+.1f} poin) dengan <b>{Xtr.shape[1] / max(len(sel_feats), 1):.0f}× lebih sedikit fitur</b>."
               if diff >= 0 else
               f"Akurasi turun {abs(diff):.1f} poin, tetapi fiturnya <b>{Xtr.shape[1] / max(len(sel_feats), 1):.0f}× lebih sedikit</b>. Ini trade-off antara akurasi dan kesederhanaan model.")
        html('<style>.cmpx{padding:.8rem 1rem!important}.cmpx .card-h{margin-bottom:.2rem}.cmpx .card-h h3{font-size:1rem}'
             '.cmpx .goal-item{padding:.4rem 0}.cmpx .goal-top{margin-bottom:.3rem}.cmpx .goal-ic{width:28px;height:28px}'
             '.cmpx .goal-t{font-size:.86rem}.cmpx .goal-s{font-size:.8rem}.cmpx .goal-pct{font-size:.92rem}.cmpx p{font-size:.85rem;margin:.4rem 0 0}</style>')
        html(f'<div class="card cmpx"><div class="card-h"><h3>Impact of Feature Selection</h3><span>k = {KVAL}</span></div>{g_html}<p>{msg}</p></div>')
    with c_r:
        cm_df = rd(RESULTS / "evaluation" / f"{ROW['experiment_id']}_confusion_matrix.csv")
        if not cm_df.empty:
            n_cls = cm_df.shape[0]
            z = cm_df.iloc[:, -n_cls:].to_numpy(dtype=int)
            tot_cm = max(int(z.sum()), 1)
            lbls = [cmap.get(i, str(i)) for i in range(n_cls)]
            txt_mat = [[f"<b>{z[r, c]}</b><br><span style='font-size:11px'>{z[r, c] / tot_cm * 100:.0f}%</span>" for c in range(n_cls)] for r in range(n_cls)]
            fig_cm = go.Figure(go.Heatmap(z=z, x=lbls, y=lbls, text=txt_mat, texttemplate="%{text}", textfont=dict(size=16, family=FONT_UI),
                                          colorscale=[[0, "#F1F3F8"], [1, "#A5B4FC"]], showscale=False, xgap=4, ygap=4))
            fig_cm.update_xaxes(title="Prediksi KNN")
            fig_cm.update_yaxes(title="Kelas sebenarnya", autorange="reversed")
            style_fig(fig_cm, 235, "Di mana KNN benar dan salah?", f"Lipatan luar 0: {tot_cm} data uji. Diagonal = tebakan benar.", legend=False)
            plot(fig_cm)

    tun, rec = load_knn_tuning(DS)
    if not tun.empty:
        tun = tun.sort_values("k").reset_index(drop=True)
        k_star = rec.get("recommended_k", rec.get("k_star"))
        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(x=tun["k"], y=tun["f1_macro"], mode="lines+markers", name="F1-macro validasi",
                                   line=dict(color=PRIMARY, width=3), marker=dict(size=8, color=PRIMARY, line=dict(color=WHITE, width=2))))
        if "accuracy" in tun:
            fig_t.add_trace(go.Scatter(x=tun["k"], y=tun["accuracy"], mode="lines+markers", name="Akurasi validasi",
                                       line=dict(color=TURQ, width=2.4, dash="dot"), marker=dict(size=6)))
        if k_star is not None:
            fig_t.add_vline(x=int(k_star), line_dash="dash", line_color=PINK, line_width=2, annotation_text=f"k terbaik = {k_star}",
                            annotation_font=dict(color=INK, size=13))
        fig_t.update_xaxes(title="Jumlah tetangga (k)", tickmode="array", tickvals=tun["k"].astype(int).tolist(), ticktext=[str(int(x)) for x in tun["k"]])
        fig_t.update_yaxes(title="Skor")
        style_fig(fig_t, 230, f"Bagaimana k dipilih untuk {DS}?", "Tiap k dicoba dengan validasi silang 5 lipatan (dirata-ratakan lintas 5 lipatan luar), lalu dipakai k dengan F1-macro terbaik.")
        plot(fig_t)


def page_knn():
    page_header("How KNN Works",
                "KNN (K-Nearest Neighbors) adalah \"juri\" dalam eksperimen ini. Dia menilai seberapa bagus sebuah subset fitur. "
                "Idenya sederhana: untuk menebak kelas sesuatu, lihat siapa tetangga terdekatnya, lalu ikuti suara terbanyak.")
    callout("tip", "Analogi", "Mau tahu kamu cocok tinggal di kompleks mana? Lihat 5 rumah terdekat. Kalau 4 dari 5 tetangga adalah keluarga muda, kamu kemungkinan di kompleks keluarga muda. Itu KNN dengan k = 5.")

    section("Play with KNN, Step by Step", "Mulai dari ① lalu maju satu per satu. Geser bintang untuk melihat kapan tebakannya berubah.", num="A")
    _knn_playground()

    section("Mini Lab: Why Too Many Features Hurt", "Inilah alasan seleksi fitur ada. Tambahkan fitur yang tidak berguna dan lihat akurasi KNN turun.", num="B")
    _noise_lab()

    section("KNN on Real Data", "Sekarang KNN yang sama pada dataset medis, memakai fitur yang dipilih oleh metaheuristic.", num="C")
    dataset_picker("knnpage")
    _knn_real()


# ═════════════════════════════════════════════════════════════════════════════
# Halaman: SELEKSI FITUR (METAHEURISTIC)
# ═════════════════════════════════════════════════════════════════════════════
def flow(steps: list[str], color: str = PRIMARY) -> str:
    cells = []
    for i, t in enumerate(steps):
        cells.append(f'<span class="chip" style="border-color:{rgba(color, .35)};background:{rgba(color, .06)};color:{INK}"><b style="color:color-mix(in srgb,{color} 68%,#000)">{i + 1}</b> {t}</span>')
    return '<div style="display:flex;flex-wrap:wrap;gap:.4rem;align-items:center;margin:.5rem 0">' + '<span style="color:#94A3B8">→</span>'.join(cells) + '</div>'


def _try_yourself():
    split = load_prep_split("WDBC")
    if split is None or "WDBC" not in DATASETS:
        st.info("Mini game ini memakai data WDBC hasil preprocessing, yang belum tersedia di folder results.")
        return
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    Xtr, _, ytr, _ = split
    eff = feature_effect("WDBC")
    pool = eff.sort_values("abs_d", ascending=False)["feature"].head(14).tolist() if not eff.empty else list(Xtr.columns[:14])
    default = pool[:3]
    pick = st.multiselect("Pilih fitur WDBC yang mau kamu pakai (boleh sedikit atau banyak)", pool, default=default, key="try_feats",
                          format_func=lambda f: feat_label("WDBC", f))
    n_all = Xtr.shape[1]
    # Sama dengan penelitian: validasi silang 5 lipatan (seed 42) pada data latih, scaler di-fit pada bagian latih tiap lipatan,
    # KNN Euclidean, akurasi = rata-rata 5 lipatan validasi.
    k_try = int(load_knn_tuning("WDBC")[1].get("k_star", 5))
    ytr_a = np.asarray(ytr).ravel()
    _folds = []
    for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=42).split(Xtr, ytr_a):
        sc = StandardScaler().fit(Xtr.iloc[tr_i])
        _folds.append((pd.DataFrame(sc.transform(Xtr.iloc[tr_i]), columns=Xtr.columns), ytr_a[tr_i],
                       pd.DataFrame(sc.transform(Xtr.iloc[va_i]), columns=Xtr.columns), ytr_a[va_i]))

    def _val_acc(cols):
        return float(np.mean([KNeighborsClassifier(k_try).fit(a[cols], ya).score(b[cols], yb) for a, ya, b, yb in _folds]))

    all_acc = _val_acc(list(Xtr.columns))
    acc = _val_acc(pick) if pick else float("nan")
    fit = (ALPHA * (1 - acc) + BETA * len(pick) / n_all) if pick else float("nan")
    fit_all = ALPHA * (1 - all_acc) + BETA * 1.0
    gb = _best_by_scenario()
    gsel = gb[gb["dataset"] == "WDBC"] if not gb.empty else gb
    best_fit = float(gsel["fitness_validation"].min()) if not gsel.empty else None
    c1, c2, c3 = st.columns(3, gap="medium")
    c1.metric("Akurasi validasi", f"{acc * 100:.1f}%" if pick else "—", delta=f"{(acc - all_acc) * 100:+.1f} poin vs semua 30 fitur" if pick else None, delta_color="off")
    c2.metric("Fitness kamu (makin kecil makin baik)", f"{fit:.4f}" if pick else "—", delta=f"semua fitur: {fit_all:.4f}", delta_color="off")
    c3.metric("Fitness terbaik dari metaheuristic", f"{best_fit:.4f}" if best_fit is not None else "—",
              help="Fitness validasi terbaik pada WDBC dari kedua skenario (Direct dan MICC + Clustering) dan ketiga metode, dengan rumus yang sama seperti di sini.")
    html(f'<div class="small">Dihitung seperti pada penelitian: KNN dengan k = {k_try}, validasi silang 5 lipatan pada data latih, fitness = 0,8 × error + 0,2 × (fitur dipakai ÷ 30). '
         f'Kamu memilih <b>{len(pick)}</b> dari 30 fitur. Jumlah seluruh kombinasi yang mungkin: <b>{2 ** 30:,}</b>. '
         f'Metaheuristic menjelajahi kombinasi ini secara otomatis, dan jauh lebih sedikit yang benar-benar dievaluasi.</div>')


def _sa_demo():
    c1, c2, c3 = st.columns([1, 1, 1.4], gap="medium")
    with c1:
        T0 = st.select_slider("Suhu awal (T)", options=[10, 25, 50, 100, 200, 300, 500], value=100, key="sa_T")
    with c2:
        delta = st.slider("Seberapa buruk solusi baru? (Δ fitness)", 0.002, 0.05, 0.01, step=0.002, format="%.3f", key="sa_delta")
    Ts = np.linspace(1, 500, 250)
    p = np.exp(-delta * DELTA_SCALE / Ts)
    p_now = float(np.exp(-delta * DELTA_SCALE / T0))
    fig = go.Figure()
    for dd, colr in [(0.003, "#94A3B8"), (0.01, "#64748B"), (0.03, "#334155")]:
        fig.add_trace(go.Scatter(x=Ts, y=np.exp(-dd * DELTA_SCALE / Ts) * 100, mode="lines", name=f"Δ = {dd:.3f}",
                                 line=dict(color=colr, width=1.6, dash="dot"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=Ts, y=p * 100, mode="lines", name=f"Δ pilihanmu = {delta:.3f}", line=dict(color=ALG_COLOR["SA"], width=3.5)))
    fig.add_trace(go.Scatter(x=[T0], y=[p_now * 100], mode="markers", name="Suhu sekarang",
                             marker=dict(size=16, color=AMBER_MK, line=dict(width=3, color=INK), symbol="diamond")))
    fig.update_xaxes(title="Suhu T (makin ke kanan makin panas)")
    fig.update_yaxes(title="Peluang menerima solusi yang lebih buruk (%)", range=[0, 102])
    style_fig(fig, 330, "Makin panas, makin berani menerima solusi yang lebih buruk",
              "Aturan Metropolis: peluang terima = exp(−Δ × skala ÷ T). Saat suhu turun, SA makin pelit dan makin fokus.")
    with c3:
        html(f'<div class="card" style="margin-top:1.6rem"><div class="kpi-v" style="font-size:2rem;color:{ALG_TEXT["SA"]}">{p_now * 100:.0f}%</div>'
             f'<div class="kpi-s">peluang SA menerima solusi yang lebih buruk pada T = {T0} dan Δ = {delta:.3f}.</div>'
             f'<div class="small" style="margin-top:.5rem">Solusi yang lebih baik <b>selalu</b> diterima. Solusi yang lebih buruk kadang diterima supaya SA tidak terjebak di solusi lokal.</div></div>')
    plot(fig, key="sa_demo_plot")


def page_meta():
    page_header("Feature Selection with Metaheuristics",
                "Tugasnya: dari ribuan fitur, pilih subset yang membuat KNN akurat tetapi tetap ringkas. Karena kombinasinya terlalu banyak untuk dicoba satu-satu, "
                "kita meminjam ide dari alam: evolusi (GA) dan pendinginan logam (SA).")

    section("A Solution Is Just a Checklist", "Setiap solusi ditulis sebagai deretan bit. Bit 1 berarti fitur dipakai, bit 0 berarti dibuang.", num="A")
    demo = "10110010"
    tiles = "".join(f'<div class="hbit {"on" if b == "1" else ""}"><span class="bv">{b}</span><span class="bi">F{i + 1}</span></div>' for i, b in enumerate(demo))
    html(f'<div class="card"><div class="card-h"><h3>One Solution (Chromosome) with 8 Features</h3><span>4 fitur dipakai: F1, F3, F4, F7</span></div>'
         f'<div class="hero-bits-grid">{tiles}</div>'
         f'<div class="small" style="margin-top:.7rem">Dengan 30 fitur ada 2³⁰ ≈ 1,07 miliar kemungkinan daftar centang. Pada Leukemia (5.147 fitur) jumlahnya astronomis.</div></div>')
    st.markdown("**Coba sendiri:** jadilah \"algoritmanya\" sebentar. Pilih fitur WDBC lalu lihat skornya.")
    _try_yourself()

    section("How Is a Solution Scored?", "Dengan satu angka bernama fitness. Makin kecil, makin baik.", num="B")
    n_search = len(NAMES)
    n_sel = int(ROW["n_selected"])
    err_val = float(META.get("best_error") if META.get("best_error") is not None else (1.0 - float(ROW["accuracy"])))
    fit_val = float(ROW["fitness_validation"])
    term_err, term_feat = ALPHA * err_val, BETA * (n_sel / max(n_search, 1))
    p_err = (term_err / max(term_err + term_feat, 1e-9)) * 100
    cf1, cf2 = st.columns([1.2, 1], gap="medium")
    with cf1:
        html(f'<div class="card"><div class="card-h"><h3>Fitness Formula</h3></div>'
             f'<div style="font-family:var(--mono);font-size:1rem;font-weight:500;color:{INK};background:#F1F3F8;padding:.8rem 1rem;border-radius:10px">'
             f'fitness = 0,8 × error KNN + 0,2 × (fitur dipakai ÷ total fitur)</div>'
             f'<p style="margin-top:.7rem"><b>80%</b> bobotnya untuk akurasi (error KNN di data validasi), <b>20%</b> untuk kehematan fitur. '
             f'Jadi solusi terbaik adalah yang <b>akurat sekaligus ringkas</b>.</p></div>')
    with cf2:
        html(f'<div class="card"><div class="card-h"><h3>Real Example</h3><span>{DS} · {ALG_SHORT[ALG]}</span></div>'
             f'<div style="font-family:var(--mono);font-size:.9rem;color:{INK};background:#F1F3F8;padding:.7rem .9rem;border-radius:10px;margin-bottom:.6rem">'
             f'0,8 × {err_val:.4f} + 0,2 × ({n_sel}/{n_search}) = <b style="color:{PRIMARY}">{fit_val:.5f}</b></div>'
             f'<div class="vrow"><div class="vtop"><span>Bagian error KNN</span><span>{term_err:.5f}</span></div><div class="vtrack"><div class="vfill" style="width:{p_err:.1f}%;background:{BLUE}"></div></div></div>'
             f'<div class="vrow"><div class="vtop"><span>Bagian jumlah fitur</span><span>{term_feat:.5f}</span></div><div class="vtrack"><div class="vfill" style="width:{100 - p_err:.1f}%;background:{PINK}"></div></div></div></div>')

    section("Which Features Enter the Search? (MICC)", "Filter awal yang menyaring fitur sebelum GA, SA, atau Hybrid bekerja. MICC = Mutually Informed Correlation Coefficient.", num="C")
    html('<div class="fgd two">'
         '<div class="fgc" style="--c:#030712"><div class="fgh"><span class="fgn">R</span><b>Relevansi: Mutual Information (MI)</b></div>'
         '<p>Mengukur seberapa besar informasi fitur <i>f</i>&nbsp;tentang kelas <i>y</i>. Bernilai 0 bila keduanya saling lepas, dan makin besar bila fitur makin membantu menebak kelas.</p>'
         '</div>'
         '<div class="fgc" style="--c:#1F6F85"><div class="fgh"><span class="fgn">D</span><b>Redundansi: rata-rata |PCC|</b></div>'
         '<p>Mengukur seberapa mirip fitur <i>f</i>&nbsp;dengan fitur lain, memakai rata-rata nilai absolut korelasi Pearson (PCC). Makin besar, makin banyak informasinya yang sudah terwakili fitur lain.</p>'
         '</div></div>')
    html('<p class="small" style="margin:.4rem 0 .9rem">Skor MICC = 0,9 × relevansi − 0,1 × redundansi, sehingga relevansi diutamakan dan redundansi menjadi penalti. Rumus lengkapnya ada di halaman Methodology, tab Formulas.</p>')
    html('<div class="card"><div class="card-h"><h3>Urutan kerja MICC</h3><span>dihitung dari data latih lipatan luar saja</span></div><div class="stl">'
         '<div><i>1</i><p><b>Relevansi.</b> Hitung MI untuk setiap fitur terhadap kelas.</p></div>'
         '<div><i>2</i><p><b>Redundansi.</b> Hitung rata-rata |PCC| setiap fitur terhadap fitur lainnya.</p></div>'
         '<div><i>3</i><p><b>Skor.</b> Gabungkan menjadi skor MICC dengan bobot 0,9 dan 0,1.</p></div>'
         '<div><i>4</i><p><b>Seleksi.</b> Urutkan dari skor tertinggi dan ambil <i>d</i> fitur teratas (WDBC 20 dari 30, SPECTF 30 dari 44, Leukemia 500 dari 5.147).</p></div>'
         '<div><i>5</i><p><b>Pencarian.</b> GA, SA, atau Hybrid mencari subset terbaik hanya dari <i>d</i> fitur itu.</p></div>'
         '<div><i>6</i><p><b>Clustering.</b> Pada skenario <code>MICC_CLUSTER</code>, populasi awal dibentuk dengan mengelompokkan kandidat acak berdasarkan kemiripan, lalu solusi terbaik tiap kelompok dipakai sebagai titik awal.</p></div>'
         '</div></div>')

    section("Three Methods, One Goal", "Ketiganya mencari daftar centang terbaik, hanya caranya berbeda.", num="D")
    def _mc2(key, ico, name, tag, analogy, tiles):
        tl = "".join(f'<div class="mc2s"><i>{n}</i><div><b>{k}{"" if k.endswith("?") else ":"}</b> {v}</div></div>' for n, (k, v) in enumerate(tiles, 1))
        return (f'<div class="mc2" style="--c:{ALG_COLOR[key]};--t:{ALG_TEXT[key]}">'
                f'<div class="mc2h"><span class="mc2i">{ico}</span><div><h4>{name}</h4><p>{tag}</p></div></div>'
                f'<div class="mc2q"><em>Analogi</em>{analogy}</div>'
                f'<div class="mc2l">Urutan kerjanya</div><div class="mc2g">{tl}</div></div>')

    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        html(_mc2("GA", "GA", "Genetic Algorithm", ALG_TAGLINE["GA"],
                  "Seleksi alam. Yang bugar kawin, anaknya mewarisi sifat orang tuanya.",
                  [("Populasi", "banyak kandidat sekaligus"), ("Tournament", "3 kandidat diadu, terkecil jadi induk"),
                   ("Crossover", "dua induk bertukar sebagian bit"), ("Mutation", "beberapa bit dibalik acak"),
                   ("Elitism", "2 terbaik lolos tanpa diubah")]))
    with m2:
        html(_mc2("SA", "SA", "Simulated Annealing", ALG_TAGLINE["SA"],
                  "Menempa logam. Panas dulu supaya lentur, lalu didinginkan pelan agar strukturnya rapi.",
                  [("Mulai", "dari satu solusi acak"), ("Tetangga", "balik satu bit saja"),
                   ("Lebih baik?", "langsung diterima"), ("Lebih buruk?", "kadang diterima, tergantung suhu"),
                   ("Suhu turun", "tiap langkah, jadi makin selektif")]))
    with m3:
        html(_mc2("Hybrid_GA_SA", "GA+SA", "Hybrid GA–SA", ALG_TAGLINE["Hybrid_GA_SA"],
                  "Tiap pencari dibekali peta yang dipoles dulu (SA), baru berlomba (GA).",
                  [("Populasi awal", "dibentuk dengan cluster"), ("SA tiap agen", "dipoles satu per satu"),
                   ("Hasil SA", "jadi populasi awal GA"), ("GA berjalan", "seperti biasa sampai berhenti"),
                   ("Imbalannya", "awal lebih kuat, tetapi lebih lama")]))
    html('<div style="height:2.2rem"></div>')
    st.markdown("#### SA Temperature Lab")
    _sa_demo()

    section("Watch the Bits Change", "Pilih eksperimen, lalu telusuri bit demi bit bagaimana solusi terbaik ditemukan.", num="E")
    html('<div class="howto"><div><b>1</b><span>Pilih eksperimen di panel kiri</span></div>'
         '<div><b>2</b><span>Geser slider generasi atau iterasi</span></div>'
         '<div><b>3</b><span>Baca tab penjelasan di bawah slider</span></div></div>')
    rail, out = st.columns([1, 2.35], gap="large")
    with rail:
        with st.container(key="repl_rail"):
            experiment_picker("meta")
    with out:
        html(ctx_chips())
        n_search = len(NAMES)
        n_sel = int(ROW["n_selected"])
        chr_head = (f'<div class="card-h"><h3>Best Solution ({n_sel} active of {n_search:,} bits)</h3>'
                    f'<span>{"ruang pencarian setelah MICC" if SCEN == "MICC_CLUSTER" else "seluruh fitur"}</span></div>'
                    f'<p>Setiap kotak adalah satu fitur. <b>Bit 1</b> dipakai KNN, <b>bit 0</b> dibuang. Arahkan kursor ke kotak untuk melihat nama fitur.</p>')
        if BEST_MASK:
            max_st = max(0, len(BEST_MASK) - 40)
            st_bit = st.slider("Geser jendela bit", 0, max_st, 0, key=f"hero_sl_{RDIR.name}") if max_st > 0 else 0
            render_hero_bit_grid(BEST_MASK, NAMES, start=st_bit, limit=40, header_html=chr_head)
        else:
            html(f'<div class="card">{chr_head}</div>')

        st.markdown(f"#### Replay: {ALG_NAME[ALG]}")
        st.caption("Gunakan tombol dan slider untuk maju atau mundur satu langkah, dan lihat bit mana yang berubah.")
        if ALG == "SA":
            _render_sa_stage(rd(RDIR / "sa_steps.csv"), prefix=RDIR.name)
        else:
            _render_ga_hybrid_stage()



# ═════════════════════════════════════════════════════════════════════════════
# Halaman: HASIL
# ═════════════════════════════════════════════════════════════════════════════
def _exp_conv(ds, alg, row):
    cv = get_convergence(ds, alg, str(row["experiment_id"]))
    return cv if (cv is not None and not cv.empty and len(cv) > 1) else pd.DataFrame()


def _method_verdict_cards(ds: str):
    b = {}
    for a in ALG_KEYS:
        g = GROUPS[(GROUPS["dataset"] == ds) & (GROUPS["algorithm"] == a)]
        if not g.empty:
            b[a] = best_row(g)
    if not b:
        return b
    w_fit = min(b, key=lambda a: b[a]["fitness_validation"])
    w_acc = max(b, key=lambda a: b[a]["accuracy"])
    w_red = max(b, key=lambda a: b[a]["feature_reduction_pct"])
    w_spd = min(b, key=lambda a: b[a]["runtime_seconds"])
    cols = st.columns(len(b), gap="medium")
    for col, a in zip(cols, b):
        r = b[a]
        badges = []
        if a == w_fit:
            badges.append("Fitness terbaik")
        if a == w_acc:
            badges.append("Akurasi tertinggi")
        if a == w_red:
            badges.append("Paling hemat fitur")
        if a == w_spd:
            badges.append("Tercepat")
        bd = "".join(f'<span class="vbadge">★ {t}</span>' for t in badges)
        crown = '<span class="vcrown">Terpilih</span>' if a == w_fit else ""
        with col:
            html(f'<div class="vcard{" win" if a == w_fit else ""}" style="--c:{ALG_COLOR[a]}">'
                 f'<div class="vh"><span class="vdot"></span><b style="color:{ALG_TEXT[a]}">{ALG_SHORT[a]}</b>{crown}</div>'
                 f'<div class="vchips"><span>{SCEN_BTN[r["scenario"]]}</span><span>{cfg_name(r["config_id"])}</span><span>k = {int(r["k"])}</span></div>'
                 f'<div class="vgrid">'
                 f'<div class="vt" style="grid-column:1/-1"><small>Fitness validasi (makin kecil makin baik)</small><b>{r["fitness_validation"]:.4f}</b></div>'
                 f'<div class="vt"><small>Akurasi test</small><b>{r["accuracy"] * 100:.1f}%</b></div>'
                 f'<div class="vt"><small>F1-macro</small><b>{r["f1_macro"]:.3f}</b></div>'
                 f'<div class="vt"><small>ROC-AUC</small><b>{_f3(r.get("roc_auc"))}</b></div>'
                 f'<div class="vt"><small>Fitur terpilih</small><b>{r["n_selected"]:.0f}</b></div>'
                 f'<div class="vt"><small>Waktu</small><b>{r["runtime_seconds"]:.1f} s</b></div></div>'
                 f'<div class="vbadges">{bd}</div></div>')
    return b


def page_results():
    page_header("Results",
                "Setelah semua metode dijalankan, saatnya melihat hasilnya. Mulai dari ringkasan, lalu bandingkan tiga metode, dan terakhir periksa apakah seleksi fitur benar-benar membantu.")

    # ── 1. Ringkasan cepat tiga metode ────────────────────────────────
    section("Who Wins on " + DS + "?", "Untuk tiap metode diambil kombinasi dengan fitness validasi terbaik (bukan skor test, supaya adil).", num=1)
    dataset_picker("respage")
    b_map = _method_verdict_cards(DS)
    if len(b_map) >= 2:
        w_fit = min(b_map, key=lambda a: b_map[a]["fitness_validation"])
        w_spd = min(b_map, key=lambda a: b_map[a]["runtime_seconds"])
        callout("tip", "Quick take",
                f"Pada {DS}, <b>{ALG_NAME[w_fit]}</b> menghasilkan fitness validasi terbaik ({b_map[w_fit]['fitness_validation']:.4f}). "
                f"Yang tercepat adalah <b>{ALG_NAME[w_spd]}</b> ({b_map[w_spd]['runtime_seconds']:.1f} detik).")

    # ── 2. Eksperimen pilihanmu ───────────────────────────────────────
    section("Deep Dive into One Experiment", "Pilih kombinasi, lalu lihat skor, kurva belajar, dan fitur apa yang terpilih.", num=2)
    rail, out = st.columns([1, 2.35], gap="large")
    with rail:
        experiment_picker("res")
    with out:
        html(ctx_chips())

        n_search = len(NAMES)
        acc, f1_, nsel = float(GM["accuracy"]), float(GM["f1_macro"]), float(GM["n_selected"])
        auc_ = _f3(GM.get("roc_auc"))
        try:
            _sd_acc = float(GM.get("accuracy_fsd"))
        except Exception:
            _sd_acc = float("nan")
        red, rt = float(GM["feature_reduction_pct"]), float(GM["runtime_seconds"])
        n_orig = int(DATASET_INFO[DS]["features"])
        base_acc = _baseline_acc(DS, KVAL)
        base_txt = (f"KNN semua fitur: {base_acc * 100:.1f}% ({(acc - base_acc) * 100:+.1f} poin)" if base_acc is not None else "Baseline belum tersedia")
        if _sd_acc == _sd_acc:
            base_txt += f" · SD antar lipatan {_sd_acc * 100:.1f}"
        fit_ = float(GM["fitness_validation"])
        base_auc = _baseline_metric(DS, KVAL, "roc_auc")
        base_f1 = _baseline_metric(DS, KVAL, "f1_macro")
        auc_sub = f"Semua fitur: {base_auc:.3f}" if base_auc is not None else "Skor pemisah kelas"
        f1_sub = f"Semua fitur: {base_f1:.3f}" if base_f1 is not None else "Adil untuk kelas tak seimbang"
        base_txt = (f"Semua fitur: {base_acc * 100:.1f}% ({(acc - base_acc) * 100:+.1f})" if base_acc is not None else "Baseline belum tersedia")
        kpi_row([
            (AMBER, "award", "Fitness", f"{fit_:.4f}", "Makin kecil makin baik"),
            (BLUE, "chart", "Accuracy", f"{acc * 100:.1f}%", base_txt),
            (TURQ, "target", "F1-macro", f"{f1_:.3f}", f1_sub),
            (PINK, "compass", "ROC-AUC", f"{auc_}", auc_sub),
            (PINK, "filter", "Features", f"{nsel:.0f}", f"dari {n_orig:,} · reduksi {red:.1f}%"),
            (LAV, "clock", "Search time", f"{rt:.1f} s", f"Rata-rata {len(runs_match)} seed"),
        ], cols=6)

        c1, c2 = st.columns([1.5, 1], gap="medium")
        with c1:
            cv = _exp_conv(DS, ALG, ROW)
            if not cv.empty:
                prog = 100.0 * (cv["step"] - cv["step"].min()) / max(cv["step"].max() - cv["step"].min(), 1)
                fig = go.Figure()
                if "mean_pop" in cv.columns and cv["mean_pop"].notna().any():
                    fig.add_trace(go.Scatter(x=prog, y=cv["mean_pop"], mode="lines", name="Rata-rata populasi",
                                             line=dict(color=MUTE, width=2, dash="dot")))
                fig.add_trace(go.Scatter(x=prog, y=cv["best"], mode="lines", name="Terbaik sejauh ini",
                                         line=dict(color=ALG_COLOR[ALG], width=3.4, shape="spline", smoothing=0.5),
                                         fill="tozeroy", fillcolor=rgba(ALG_COLOR[ALG], .07)))
                fig.update_xaxes(title="Progres pencarian (%)", ticksuffix="%")
                fig.update_yaxes(title="Fitness validasi (makin kecil makin baik)")
                style_fig(fig, 340, "Apakah pencarian makin pintar seiring waktu?",
                          f"Kurva {ALG_SHORT[ALG]} pada seed {int(ROW['seed'])}. Turun cepat di awal lalu mendatar berarti sudah konvergen.")
                plot(fig, key="res_conv")
            else:
                html('<div class="card"><div class="card-h"><h3>Learning Curve</h3></div><p>Log langkah pencarian tidak tersedia untuk kombinasi ini.</p></div>')
        with c2:
            n_sel_best = int(round(nsel))  # rata-rata 5 seed, sama dengan kartu Features used
            fig_d = go.Figure(go.Pie(values=[n_sel_best, max(n_orig - n_sel_best, 0)], labels=["Dipakai", "Dibuang"], hole=.66, sort=False,
                                     marker=dict(colors=[ALG_COLOR[ALG], "#E2E8F0"], line=dict(color=WHITE, width=3)),
                                     textinfo="none", hovertemplate="%{label}: %{value} fitur<extra></extra>"))
            fig_d.add_annotation(text=f"<b style='font-size:30px;color:{INK}'>{n_sel_best}</b><br><span style='font-size:12px;color:{STEEL}'>dari {n_orig:,} fitur</span>",
                                 showarrow=False, x=.5, y=.5)
            style_fig(fig_d, 316, "Berapa fitur yang tersisa?", f"Rata-rata {len(runs_match)} seed untuk konfigurasi terpilih.", legend=True)
            plot(fig_d, key="res_donut")

        # Tabel fitur terpilih
        if SEL_FEATS:
            eff = feature_effect(DS)
            eff_map = dict(zip(eff["feature"], eff["abs_d"])) if not eff.empty else {}
            mx = max(eff_map.values()) if eff_map else 1.0
            rows = []
            for f in SEL_FEATS[:60]:
                e = eff_map.get(f)
                bar = (f'<div style="display:flex;align-items:center;gap:.5rem"><div style="flex:1;height:8px;background:#EEF2F7;border-radius:6px;min-width:60px">'
                       f'<div style="width:{min(e / max(mx, 1e-9), 1) * 100:.0f}%;height:8px;border-radius:6px;background:{PRIMARY}"></div></div>'
                       f'<span style="font-family:var(--mono);font-size:.78rem;color:{BODY}">{e:.2f}</span></div>') if e is not None else "—"
                rows.append(f'<tr><td><b>{feat_label(DS, f)}</b></td><td style="color:{BODY}">{feat_meaning(DS, f) or "—"}</td><td style="min-width:140px">{bar}</td></tr>')
            extra = f'<div class="small" style="margin-top:.5rem">Menampilkan 60 dari {len(SEL_FEATS)} fitur terpilih.</div>' if len(SEL_FEATS) > 60 else ""
            html(f'<div class="card"><div class="card-h"><h3>Features Picked by {ALG_SHORT[ALG]}</h3><span>{len(SEL_FEATS)} fitur</span></div>'
                 f'<div class="small" style="margin-bottom:.5rem">Kolom terakhir ({"daya pembeda" if eff_map else "tidak tersedia"}) menunjukkan seberapa kuat fitur itu memisahkan dua kelas. Makin panjang, makin informatif.</div>'
                 f'<div style="max-height:420px;overflow:auto"><table class="ftbl"><thead><tr><th>Fitur</th><th>Artinya</th><th>Daya pembeda</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>{extra}</div>')

    # ── 3. Pembanding ─────────────────────────────────────────────────
    section("Does Feature Selection Really Help?", "Tiga cara melihatnya. Pilih tab di bawah.", num=3)
    t1, t2, t3 = st.tabs(["Head-to-Head", "Accuracy vs Size", "vs No Selection"])
    g_ds = GROUPS[GROUPS["dataset"] == DS]
    with t1:
        fig_cv = go.Figure()
        for a in ALG_KEYS:
            if a not in b_map:
                continue
            br = b_map[a]
            m = SUMM[(SUMM["dataset"] == DS) & (SUMM["algorithm"] == a) & (SUMM["scenario"] == br["scenario"])
                     & (SUMM["config_id"] == br["config_id"]) & (SUMM["k"] == int(br["k"])) & (SUMM["seed"] == 42)]
            if m.empty:
                continue
            cv = _exp_conv(DS, a, m.iloc[0])
            if cv.empty:
                continue
            prog = 100.0 * (cv["step"] - cv["step"].min()) / max(cv["step"].max() - cv["step"].min(), 1)
            fig_cv.add_trace(go.Scatter(x=prog, y=cv["best"], mode="lines", name=f"{ALG_SHORT[a]} ({cfg_name(br['config_id'])})",
                                        line=dict(color=ALG_COLOR[a], width=3.2, shape="spline", smoothing=0.5)))
        if len(fig_cv.data):
            fig_cv.update_xaxes(title="Progres pencarian (%)", ticksuffix="%")
            fig_cv.update_yaxes(title="Fitness validasi terbaik (makin kecil makin baik)")
            style_fig(fig_cv, 360, f"Siapa yang menemukan solusi bagus paling cepat? ({DS})",
                      "Setiap metode memakai kombinasi terbaiknya masing-masing. Kurva yang lebih rendah dan lebih cepat turun lebih baik.")
            plot(fig_cv, key="res_h2h")
            try:
                _fin = {a: float(b_map[a]["fitness_validation"]) for a in ALG_KEYS if a in b_map}
                _bw = min(_fin, key=_fin.get)
                _ws = sorted(_fin.items(), key=lambda x: x[1])
                meaning(f"Di {DS}, <b>{ALG_SHORT[_bw]}</b> berakhir dengan fitness validasi terendah ({_fin[_bw]:.4f}), jadi itulah solusi terbaik. "
                        + (f"Selisihnya dengan {ALG_SHORT[_ws[1][0]]} ({_ws[1][1]:.4f}) kecil" if len(_ws) > 1 and _ws[1][1] - _ws[0][1] < 0.01 else "Metode lain tertinggal cukup jauh")
                        + ", dan kurva yang turun lebih cepat berarti solusi bagus ditemukan lebih awal.")
            except Exception:
                pass
        else:
            st.info("Log konvergensi belum tersedia untuk perbandingan ini.")
    with t2:
        d = g_ds.assign(Metode=g_ds["algorithm"].map(ALG_SHORT), Skenario=g_ds["scenario"].map(SCEN_NAME),
                        Setelan=g_ds["config_id"].map(cfg_name))
        fig_tr = px.scatter(d, x="n_selected", y="f1_macro", color="Metode", symbol="Skenario", render_mode="svg",
                            hover_data=["Setelan", "k", "accuracy", "runtime_seconds"],
                            color_discrete_map={ALG_SHORT[a]: ALG_COLOR[a] for a in ALG_KEYS},
                            labels={"n_selected": "Jumlah fitur terpilih", "f1_macro": "F1-macro test"})
        fig_tr.update_traces(marker=dict(size=11, opacity=.8, line=dict(width=1.2, color=WHITE)))
        style_fig(fig_tr, 380, f"Akurat atau ringkas? ({DS})",
                  "Setiap titik adalah satu kombinasi. Pojok kiri-atas = fitur sedikit sekaligus akurat, itu yang kita cari.")
        plot(fig_tr, key="res_tradeoff")
        try:
            _bp = d.loc[d["f1_macro"].idxmax()]
            meaning(f"F1-macro tertinggi di {DS} adalah <b>{_bp['f1_macro']:.3f}</b> ({_bp['Metode']}), dengan {int(_bp['n_selected'])} fitur terpilih. "
                    f"Titik yang lebih ke kiri tetapi tetap tinggi berarti fitur lebih sedikit tanpa mengorbankan kualitas.")
        except Exception:
            pass
    with t3:
        bl = load_baseline()
        if bl.empty or "algorithm" not in bl.columns:
            st.info("File baseline_metrics.csv belum ada. Jalankan bagian 17.4 pada notebook untuk membuatnya.")
        else:
            rows_b = []
            for nm, label in [("Baseline_AllFeatures", "KNN semua fitur (tanpa seleksi)")]:
                x = bl[(bl["dataset"] == DS) & (bl["algorithm"] == nm)]
                if not x.empty:
                    rows_b.append((label, float(x["accuracy"].mean()) * 100, float(x["n_features"].mean()) if "n_features" in x.columns else None, STEEL if nm == "Baseline_AllFeatures" else MUTE))
            for a in ALG_KEYS:
                if a in b_map:
                    rows_b.append((f"{ALG_SHORT[a]} (terbaik)", float(b_map[a]["accuracy"]) * 100, float(b_map[a]["n_selected"]), ALG_COLOR[a]))
            if rows_b:
                fig_b = go.Figure(go.Bar(
                    y=[r[0] for r in rows_b][::-1], x=[r[1] for r in rows_b][::-1], orientation="h",
                    marker=dict(color=[r[3] for r in rows_b][::-1], cornerradius=8),
                    text=[f"{r[1]:.1f}%" + (f" · {r[2]:.0f} fitur" if r[2] is not None else "") for r in rows_b][::-1], textposition="outside",
                    hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
                fig_b.update_xaxes(title="Akurasi test (%)", range=[0, 118])
                style_fig(fig_b, 120 + 52 * len(rows_b), f"Metaheuristic vs tanpa seleksi ({DS})",
                          "Kalau bar metaheuristic mirip atau lebih tinggi dengan fitur jauh lebih sedikit, seleksi fitur berhasil.", legend=False)
                plot(fig_b, key="res_base")
                try:
                    _ab = [x for x in rows_b if x[0].startswith("KNN semua")]
                    _bm = max([x for x in rows_b if x[0].endswith("(terbaik)")], key=lambda x: x[1])
                    if _ab and _ab[0][2]:
                        _d = _bm[1] - _ab[0][1]
                        meaning(f"{_bm[0].replace(' (terbaik)', '')} mencapai {_bm[1]:.1f}% ({_d:+.1f} poin dibanding KNN semua fitur, {_ab[0][1]:.1f}%) "
                                f"dengan {_bm[2]:.0f} fitur, bukan {_ab[0][2]:.0f}. Jadi {'seleksi fitur membantu' if _d >= -0.5 else 'ada sedikit penurunan akurasi sebagai harga fitur yang lebih sedikit'}.")
                except Exception:
                    pass

# ═════════════════════════════════════════════════════════════════════════════
# 11b. BANDINGKAN SENDIRI (pilih metode, parameter, dataset, skenario, k secara bebas)
# ═════════════════════════════════════════════════════════════════════════════
CMP_BEST, CMP_AVG = "__best__", "__avg__"
SLOT_NAMES = ["A", "B", "C", "D"]
SLOT_COLORS = [BLUE, PINK, TURQ, LAV]
# (kolom, label, makin besar makin baik, jumlah desimal)
CMP_METRICS = [
    ("accuracy", "Akurasi test", True, 4), ("f1_macro", "F1-Macro test", True, 4), ("roc_auc", "ROC-AUC test", True, 4),
    ("precision_macro", "Presisi (macro)", True, 4), ("recall_macro", "Recall (macro)", True, 4),
    ("n_selected", "Fitur terpilih", False, 1), ("feature_reduction_pct", "Reduksi fitur (%)", True, 1),
    ("fitness_validation", "Fitness validasi", False, 4), ("runtime_seconds", "Waktu (detik)", False, 2),
    ("n_evaluations", "Jumlah evaluasi fitness", False, 0),
]
CMP_DEFAULT_METRICS = ["accuracy", "f1_macro", "roc_auc", "n_selected", "feature_reduction_pct", "fitness_validation", "runtime_seconds"]


if "roc_auc" not in SUMM.columns:
    CMP_METRICS = [m for m in CMP_METRICS if m[0] != "roc_auc"]
    CMP_DEFAULT_METRICS = [m for m in CMP_DEFAULT_METRICS if m != "roc_auc"]


def _cmp_cfg_label(alg: str, v) -> str:
    if v == CMP_BEST:
        return "★ Terbaik (fitness validasi terendah)"
    if v == CMP_AVG:
        return "Rata-rata semua kombinasi"
    return combo_label(alg, v, PARAMS_BY_ID.loc[v])


def _cmp_k_label(v) -> str:
    return {CMP_BEST: "★ Terbaik", CMP_AVG: "Rata-rata semua k"}.get(v, f"k = {v}")


def _cmp_set(i: int, ds, sc, al, cf=CMP_BEST, kk=CMP_BEST):
    st.session_state.update({f"cmp_ds_{i}": ds, f"cmp_sc_{i}": sc, f"cmp_al_{i}": al, f"cmp_k_{i}": kk})
    for c in PARAM_ORDER[al]:
        st.session_state[f"cmp_p_{c}_{i}"] = CMP_BEST if cf == CMP_BEST else PARAMS_BY_ID.loc[cf, c]


def _cmp_preset(kind: str):
    a_ds = st.session_state.get("cmp_ds_0", DS)
    a_sc = st.session_state.get("cmp_sc_0", "MICC_CLUSTER")
    a_al = st.session_state.get("cmp_al_0", "GA")
    if kind == "algos":
        st.session_state["cmp_n"] = 3
        for i, al in enumerate(ALG_KEYS):
            _cmp_set(i, a_ds, a_sc, al)
    elif kind == "scen":
        st.session_state["cmp_n"] = 2
        for i, sc in enumerate(["direct", "MICC_CLUSTER"]):
            _cmp_set(i, a_ds, sc, a_al)
    elif kind == "mode":
        st.session_state["cmp_n"] = 2
        al = a_al if a_al != "SA" else "GA"
        g = GROUPS[(GROUPS["dataset"] == a_ds) & (GROUPS["scenario"] == a_sc) & (GROUPS["algorithm"] == al)]
        pair, k_same = [CMP_BEST, CMP_BEST], CMP_BEST
        if not g.empty:
            k_same = int(best_row(g)["k"])   # k yang sama di kedua sisi
        if not g.empty and "base_id" in g.columns:
            # Parameter dasar yang sama, hanya mode yang berbeda (kombinasi terbaik sebagai acuan).
            best_cfg = g.groupby("config_id")[CRIT].mean().idxmin()
            base = PARAMS_BY_ID.loc[best_cfg, "base_id"]
            cand = [f"{base}-FIXED", f"{base}-ADAPTIVE"]
            if all(c in set(g["config_id"]) for c in cand):
                pair = cand
        for i in range(2):
            _cmp_set(i, a_ds, a_sc, al, pair[i], k_same)
    elif kind == "data":
        ds_all = list(DATASETS)
        st.session_state["cmp_n"] = max(2, min(4, len(ds_all)))
        for i, d in enumerate(ds_all[:4]):
            _cmp_set(i, d, a_sc, a_al)


def _cmp_pick(label, key, options, fmt_fn, default):
    """Selectbox bila ada lebih dari satu pilihan; bila hanya satu, tampilkan nilainya saja."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = default if default in options else options[0]
    return st.selectbox(label, options, key=key, format_func=fmt_fn)


def _cmp_resolve(ds, sc, al, cf, kk):
    """Ubah pilihan (termasuk 'terbaik' dan 'rata-rata') menjadi daftar konfigurasi, k, dan run yang dipakai."""
    g = GROUPS[(GROUPS["dataset"] == ds) & (GROUPS["scenario"] == sc) & (GROUPS["algorithm"] == al)]
    if isinstance(cf, (list, tuple)):
        g = g[g["config_id"].isin(cf)]
        cf = cf[0] if len(cf) == 1 else CMP_BEST
    if cf not in (CMP_BEST, CMP_AVG):
        g = g[g["config_id"] == cf]
    if kk not in (CMP_BEST, CMP_AVG):
        g = g[g["k"] == kk]
    if g.empty:
        return None
    if cf == CMP_BEST and kk == CMP_BEST:
        r = best_row(g)
        cfs, ks = [r["config_id"]], [int(r["k"])]
    else:
        if cf == CMP_BEST:
            cfs = [g.groupby("config_id")[CRIT].mean().idxmin()]
        elif cf == CMP_AVG:
            cfs = sorted(g["config_id"].unique().tolist())
        else:
            cfs = [cf]
        g2 = g[g["config_id"].isin(cfs)]
        if kk == CMP_BEST:
            ks = [int(g2.groupby("k")[CRIT].mean().idxmin())]
        elif kk == CMP_AVG:
            ks = sorted(int(x) for x in g2["k"].unique())
        else:
            ks = [int(kk)]
    runs = SUMM[(SUMM["dataset"] == ds) & (SUMM["scenario"] == sc) & (SUMM["algorithm"] == al)
                & (SUMM["config_id"].isin(cfs)) & (SUMM["k"].isin(ks))]
    if runs.empty:
        return None
    return dict(ds=ds, sc=sc, al=al, cfs=cfs, ks=ks, runs=runs)


def _cmp_title(r) -> str:
    c = cfg_name(r["cfs"][0]) if len(r["cfs"]) == 1 else f"rata-rata {len(r['cfs'])} kombinasi"
    k = f"k={r['ks'][0]}" if len(r["ks"]) == 1 else "rata-rata semua k"
    return f"{ALG_SHORT[r['al']]} · {r['ds']} · {SCEN_BTN[r['sc']]} · {c} · {k}"


def _cmp_num(v, dec):
    if v is None or pd.isna(v):
        return "—"
    return f"{v:,.{dec}f}" if dec == 0 else f"{v:.{dec}f}"


def render_custom_compare():
    st.session_state.setdefault("cmp_n", 2)
    html(f'<div class="cs">Pilih sendiri apa yang dibandingkan: metode, parameter, dataset, skenario, dan k. '
         f'Setiap pilihan hanya menampilkan opsi yang benar-benar ada hasilnya. '
         f'<b>Terbaik</b> berarti fitness validasi terendah (bukan skor test, agar tidak memilih berdasarkan test set).</div>')

    html(f'<div style="font-size:.8rem;font-weight:500;color:{STEEL};margin:.2rem 0 .3rem">Contoh perbandingan cepat '
         f'(memakai dataset, skenario, dan algoritma pada Pilihan A)</div>')
    pc = st.columns(4)
    for col, (lbl, kind) in zip(pc, [("GA vs SA vs Hybrid", "algos"), ("Direct vs MICC", "scen"),
                                     ("Tetap vs Adaptif", "mode"), ("Antar dataset", "data")]):
        col.button(lbl, key=f"cmp_pre_{kind}", width="stretch", on_click=_cmp_preset, args=(kind,))

    n = int(st.radio("Jumlah pilihan yang dibandingkan", [2, 3, 4], horizontal=True, key="cmp_n"))
    def_al = [ALG_KEYS[0], ALG_KEYS[1], ALG_KEYS[2], ALG_KEYS[0]]
    slots = []
    cols = st.columns(n, gap="medium")
    for i in range(n):
        with cols[i]:
            nm, colr = SLOT_NAMES[i], SLOT_COLORS[i]
            html(f'<div style="display:flex;align-items:center;gap:.55rem;margin:.2rem 0 .5rem">'
                 f'<span style="width:28px;height:28px;border-radius:9px;background:{colr};color:{"#fff" if colr == BLUE else INK};display:inline-flex;'
                 f'align-items:center;justify-content:center;font-weight:500">{nm}</span>'
                 f'<b style="color:{INK}">Pilihan {nm}</b></div>')
            kd, ksc, kal, kcf, kk_ = (f"cmp_{x}_{i}" for x in ("ds", "sc", "al", "cf", "k"))
            grid = st.columns(2, gap="small")
            cnt = [0]

            def cell(grid=grid, cnt=cnt):
                cnt[0] += 1
                return grid[(cnt[0] - 1) % 2]
            with cell():
                ds = _cmp_pick("Dataset", kd, list(DATASETS), str, DS)
            sub = GROUPS[GROUPS["dataset"] == ds]
            sc_opts = [s_ for s_ in ["MICC_CLUSTER", "direct"] if s_ in sub["scenario"].unique()]
            with cell():
                sc = _cmp_pick("Fitur", ksc, sc_opts, lambda v: SCEN_BTN[v], "MICC_CLUSTER")
            sub = sub[sub["scenario"] == sc]
            al_opts = [a for a in ALG_KEYS if a in sub["algorithm"].unique()]
            with cell():
                al = _cmp_pick("Algoritma", kal, al_opts, lambda v: ALG_SHORT[v], def_al[i])
            sub = sub[sub["algorithm"] == al]
            cand = PARAMS_BY_ID.loc[sorted(sub["config_id"].unique().tolist())]
            for c in PARAM_ORDER[al]:
                opts = _sort_opts(c, cand[c].unique().tolist())
                if len(opts) >= 2:
                    opts = [CMP_BEST] + opts
                pk = f"cmp_p_{c}_{i}"
                if st.session_state.get(pk) not in opts:
                    st.session_state[pk] = opts[0]
                with cell():
                    v = st.selectbox(PARAM_INFO[c][0], opts, key=pk, help=PARAM_INFO[c][1],
                                     format_func=lambda x, c=c: "★ Terbaik" if x == CMP_BEST else param_text(c, x))
                if v != CMP_BEST:
                    cand = cand[cand[c] == v]
            cf = list(cand.index)
            sub_k = sub[sub["config_id"].isin(cf)]
            ks = sorted(int(x) for x in sub_k["k"].unique())
            k_opts = [CMP_BEST, CMP_AVG] + ks if len(ks) >= 2 else ks
            with cell():
                kk = _cmp_pick("Tetangga (k)", kk_, k_opts, _cmp_k_label, CMP_BEST)
            res = _cmp_resolve(ds, sc, al, cf, kk)
            if res is None:
                st.warning("Tidak ada hasil untuk pilihan ini.")
            else:
                note = f"{len(res['runs'])} run"
                if len(res["cfs"]) == 1:
                    note = f"k={res['ks'][0]} · {note}<br>{combo_sentence(al, PARAMS_BY_ID.loc[res['cfs'][0]])}"
                else:
                    note = f"{len(res['cfs'])} kombinasi, k = {', '.join(map(str, res['ks']))} · {note}"
                html(f'<div style="font-size:.74rem;color:{STEEL};font-weight:500;line-height:1.5;margin:.15rem 0 .9rem">{note}</div>')
            slots.append(res)

    ok = [(i, r) for i, r in enumerate(slots) if r is not None]
    if len(ok) < 2:
        st.info("Pilih minimal dua kombinasi yang memiliki hasil untuk dibandingkan.")
        return

    avail = [m for m in CMP_METRICS if m[0] in SUMM.columns and SUMM[m[0]].notna().any()]
    labels = {m[0]: m for m in avail}
    chosen = st.multiselect("Metrik yang dibandingkan", [m[0] for m in avail],
                            default=[c for c in CMP_DEFAULT_METRICS if c in labels], key="cmp_metrics",
                            format_func=lambda c: labels[c][1])
    if not chosen:
        st.info("Pilih minimal satu metrik.")
        return
    mets = [labels[c] for c in chosen]

    stats = {}
    for i, r in ok:
        stats[i] = {}
        for c, _, _, _ in mets:
            v = r["runs"][c].astype(float)
            stats[i][c] = (float(v.mean()), float(v.std(ddof=1)) if v.notna().sum() > 1 else 0.0)

    # ── Tabel perbandingan ──
    head = "".join(
        f'<th><span style="display:inline-block;width:20px;height:20px;border-radius:7px;background:{SLOT_COLORS[i]};color:{"#fff" if SLOT_COLORS[i] == BLUE else INK};'
        f'text-align:center;line-height:20px;font-weight:500;font-size:.72rem;margin-right:.35rem">{SLOT_NAMES[i]}</span>'
        f'<span class="sub">{_cmp_title(r)}</span></th>' for i, r in ok)
    body = []
    first = ok[0][0]
    for c, lbl, hib, dec in mets:
        vals = {i: stats[i][c][0] for i, _ in ok}
        valid = {i: v for i, v in vals.items() if not pd.isna(v)}
        best_i = (max(valid, key=valid.get) if hib else min(valid, key=valid.get)) if valid else None
        cells = []
        for i, _ in ok:
            m, sd = stats[i][c]
            delta = ""
            if i != first and not pd.isna(m) and not pd.isna(stats[first][c][0]):
                d = m - stats[first][c][0]
                noise = abs(d) <= max(sd, stats[first][c][1])
                good = (d > 0) == hib
                colr = STEEL if (d == 0 or noise) else (OK_C if good else BAD_C)
                delta = (f'<div style="font-size:.72rem;font-weight:500;color:{colr}">Δ vs A: {d:+.{max(dec, 1) if dec else 0}f}'
                         f'{" ≈" if noise and d != 0 else ""}</div>')
            bg = "background:#EAF7F0;" if (best_i == i and len(valid) > 1) else ""
            cells.append(f'<td style="{bg}"><b>{_cmp_num(m, dec)}</b> <span class="sub">± {_cmp_num(sd, dec)}</span>{delta}</td>')
        arrow = "↑" if hib else "↓"
        body.append(f'<tr><td style="white-space:nowrap">{lbl} <span class="sub">{arrow}</span></td>{"".join(cells)}</tr>')
    runs_row = "".join(f'<td class="sub">{len(r["runs"])} run</td>' for _, r in ok)
    html(f'<div class="card"><div class="card-h"><h3>Metric Comparison</h3><span>rata-rata ± simpangan baku antar run</span></div>'
         f'<div style="overflow-x:auto"><table class="ftbl"><thead><tr><th>Metrik</th>{head}</tr></thead>'
         f'<tbody>{"".join(body)}<tr><td class="sub">Jumlah run</td>{runs_row}</tr></tbody></table></div>'
         f'</div>')

    # ── Grafik bar per metrik ──
    nm_ = len(mets)
    ncol = min(3, nm_)
    nrow = math.ceil(nm_ / ncol)
    fig = make_subplots(rows=nrow, cols=ncol, vertical_spacing=0.2, horizontal_spacing=0.07,
                        subplot_titles=[f"{lbl} {'↑' if hib else '↓'}" for _, lbl, hib, _ in mets])
    for mi, (c, lbl, hib, dec) in enumerate(mets):
        r_, c_ = divmod(mi, ncol)
        for i, r in ok:
            m, sd = stats[i][c]
            if pd.isna(m):
                continue
            fig.add_trace(go.Bar(
                x=[SLOT_NAMES[i]], y=[m], name=f"{SLOT_NAMES[i]} · {_cmp_title(r)}", legendgroup=SLOT_NAMES[i],
                showlegend=(mi == 0), marker=dict(color=SLOT_COLORS[i], cornerradius=8),
                error_y=dict(type="data", array=[0 if pd.isna(sd) else sd], visible=True, color=INK, thickness=1.3),
                hovertemplate=f"<b>{SLOT_NAMES[i]}</b><br>{lbl}: %{{y:.{max(dec, 2)}f}}<extra></extra>",
            ), row=r_ + 1, col=c_ + 1)
    fig.update_layout(barmode="group")
    style_fig(fig, 300 * nrow + 80, "Perbandingan per metrik", "Bar = rata-rata, garis hitam = simpangan baku antar run")
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="left", x=0))
    plot(fig, key="cmp_bars")

    # ── Kurva konvergensi (hanya bila pilihan menunjuk satu run spesifik dan log tersedia) ──
    fig_cv = go.Figure()
    missing = []
    for i, r in ok:
        if len(r["cfs"]) != 1 or len(r["ks"]) != 1:
            missing.append(f"{SLOT_NAMES[i]} (rata-rata)")
            continue
        m42 = r["runs"][r["runs"]["seed"] == 42]
        cv = get_convergence(r["ds"], r["al"], str(m42.iloc[0]["experiment_id"])) if not m42.empty else pd.DataFrame()
        if cv.empty or len(cv) < 2:
            missing.append(f"{SLOT_NAMES[i]} (tanpa log)")
            continue
        prog = 100.0 * (cv["step"] - cv["step"].min()) / max(cv["step"].max() - cv["step"].min(), 1)
        fig_cv.add_trace(go.Scatter(x=prog, y=cv["best"], mode="lines", name=f"{SLOT_NAMES[i]} · {ALG_SHORT[r['al']]} {r['ds']}",
                                    line=dict(color=SLOT_COLORS[i], width=3, shape="spline", smoothing=0.6)))
    if len(fig_cv.data):
        fig_cv.update_xaxes(title="Progres optimasi (%)", ticksuffix="%")
        fig_cv.update_yaxes(title="Fitness validasi terbaik (↓)")
        style_fig(fig_cv, 340, "Kurva konvergensi (seed 42)", "Hanya untuk pilihan yang menunjuk satu kombinasi dan satu k")
        plot(fig_cv, key="cmp_conv")
    if missing:
        st.caption("Tidak ditampilkan pada kurva konvergensi: " + ", ".join(missing) + ".")




def _scaling_inputs():
    """Agregasi lintas dataset dari konfigurasi terbaik (fitness validasi terendah, rata-rata 5 seed) tiap dataset, skenario, dan metode."""
    ds_list = [d for d in DATASET_ORDER if d in SUMM["dataset"].unique()]
    n_feat = {d: int(DATASET_INFO[d]["features"]) for d in ds_list}
    keys = ["dataset", "scenario", "algorithm", "config_id", "k"]
    bs = _best_by_scenario()
    bs = bs[bs["dataset"].isin(ds_list)].copy()
    bs["k"] = bs["k"].astype(int)
    if "n_evaluations" in SUMM.columns and SUMM["n_evaluations"].notna().any():
        ev = SUMM.groupby(keys, as_index=False)["n_evaluations"].mean()
        ev["k"] = ev["k"].astype(int)
        bs = bs.merge(ev, on=keys, how="left")
    agg = bs.copy()
    agg["runs"] = agg["n_seeds"]
    agg["n_features"] = agg["dataset"].map(n_feat)
    base = rd(RESULTS / "baseline_metrics.csv")
    base_frames = {}
    if not base.empty and "algorithm" in base.columns:
        b = base[base["algorithm"] == "Baseline_AllFeatures"].dropna(subset=["k"]).copy()
        b["k"] = b["k"].astype(int)
        b = b.groupby(["dataset", "k"], as_index=False)[["accuracy", "f1_macro"]].mean()
        # Baseline pada k yang sama dengan tiap konfigurasi terbaik, lalu dirata-ratakan per skenario dan dataset.
        m = bs[["dataset", "scenario", "k"]].merge(b, on=["dataset", "k"], how="left")
        if not m.empty:
            base_frames["Baseline_AllFeatures"] = m.groupby(["scenario", "dataset"])[["accuracy", "f1_macro"]].mean()
    return ds_list, n_feat, [], agg, base_frames


def _scaling_chart(agg, n_feat, metric, ytitle, title, subtitle, scale=1.0, log_y=False, base_frames=None, key=None):
    """Satu grafik: sumbu x = dataset (urut jumlah fitur), satu garis per algoritma, satu panel per skenario."""
    scens = [s for s in ["direct", "MICC_CLUSTER"] if s in agg["scenario"].unique()]
    if metric not in agg.columns or not scens:
        return
    by_n = {v: k for k, v in n_feat.items()}
    xs = sorted(by_n)
    ticktext = [f"{by_n[n]}<br><span style='font-size:10px'>{n:,} fitur</span>" for n in xs]
    order = [by_n[n] for n in xs]
    fig = make_subplots(rows=1, cols=len(scens), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[SCEN_NAME[s] for s in scens])
    for ci, sc in enumerate(scens, 1):
        for a in ALG_KEYS:
            sub = agg[(agg["scenario"] == sc) & (agg["algorithm"] == a)].sort_values("n_features")
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["dataset"], y=sub[metric] * scale, mode="lines+markers", name=ALG_SHORT[a],
                legendgroup=a, showlegend=(ci == 1),
                line=dict(color=ALG_COLOR[a], width=3), marker=dict(size=10, color=ALG_COLOR[a], line=dict(color=WHITE, width=2)),
                customdata=sub["dataset"],
                hovertemplate="<b>%{fullData.name}</b> · %{customdata}<br>" + ytitle + ": %{y:.3f}<extra></extra>",
            ), row=1, col=ci)
        for bname, bcol, bdash, blabel in [("Baseline_AllFeatures", STEEL, "dash", "KNN semua fitur (baseline)")]:
            bf = (base_frames or {}).get(bname)
            if bf is None or metric not in bf.columns:
                continue
            if isinstance(bf.index, pd.MultiIndex):
                if sc not in bf.index.get_level_values(0):
                    continue
                bf = bf.xs(sc, level=0)
            bf = bf.reindex([by_n[n] for n in xs]).dropna()
            fig.add_trace(go.Scatter(
                x=list(bf.index), y=bf[metric] * scale, mode="lines+markers", name=blabel,
                legendgroup=bname, showlegend=(ci == 1),
                line=dict(color=bcol, width=2, dash=bdash), marker=dict(size=7, color=bcol),
                customdata=list(bf.index),
                hovertemplate="<b>%{fullData.name}</b> · %{customdata}<br>" + ytitle + ": %{y:.3f}<extra></extra>",
            ), row=1, col=ci)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=order, tickvals=order, ticktext=ticktext, showgrid=False, tickangle=0)
    fig.update_yaxes(title=ytitle, col=1, **({"type": "log"} if log_y else {}))
    if log_y:
        fig.update_yaxes(type="log")
    style_fig(fig, 360, title, subtitle)
    plot(fig, key=key)


def _scaling_story(agg, ds_sorted, base_frames):
    """Tabel ringkas per skenario yang dihitung langsung dari data (bukan teks tetap)."""
    scens = [s for s in ["direct", "MICC_CLUSTER"] if s in agg["scenario"].unique()]
    bf = (base_frames or {}).get("Baseline_AllFeatures")
    th = 'style="text-align:right;font-weight:600;padding:.4rem .7rem;border-bottom:1.5px solid #030712;white-space:nowrap"'
    th0 = 'style="text-align:left;font-weight:600;padding:.4rem .7rem;border-bottom:1.5px solid #030712"'
    td = 'style="text-align:right;padding:.4rem .7rem;border-bottom:1px solid #E5E7EB;font-variant-numeric:tabular-nums"'
    td0 = 'style="text-align:left;padding:.4rem .7rem;border-bottom:1px solid #E5E7EB"'
    out = []
    for sc in scens:
        a = agg[agg["scenario"] == sc].groupby("dataset")[
            ["accuracy", "n_selected", "feature_reduction_pct", "runtime_seconds"]].mean()
        ds_ok = [d for d in ds_sorted if d in a.index]
        if not ds_ok:
            continue
        if bf is not None:
            bf_s = bf.xs(sc, level=0) if (isinstance(bf.index, pd.MultiIndex) and sc in bf.index.get_level_values(0)) else bf
        rows = []
        for d in ds_ok:
            if bf is not None and d in bf_s.index:
                dlt = (a.loc[d, "accuracy"] - bf_s.loc[d, "accuracy"]) * 100
                dtxt = f"{dlt:+.1f}".replace("-", "−")
            else:
                dtxt = "—"
            rows.append(
                f'<tr><td {td0}>{d}</td><td {td}>{a.loc[d, "accuracy"] * 100:.1f}%</td><td {td}>{dtxt}</td>'
                f'<td {td}>{a.loc[d, "n_selected"]:,.0f}</td><td {td}>{a.loc[d, "feature_reduction_pct"]:.0f}%</td>'
                f'<td {td}>{a.loc[d, "runtime_seconds"]:.2f}</td></tr>')
        out.append(
            f'<div style="font-weight:600;margin:.9rem 0 .3rem">{SCEN_NAME[sc]}</div>'
            f'<table style="width:100%;border-collapse:collapse;font-size:.88rem;color:{INK}"><thead><tr>'
            f'<th {th0}>Dataset</th><th {th}>Akurasi test</th><th {th}>Selisih vs KNN semua fitur (poin)</th>'
            f'<th {th}>Fitur terpilih</th><th {th}>Reduksi fitur</th><th {th}>Waktu (detik)</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')
    out.append(f'<div style="font-size:.8rem;color:{STEEL};margin-top:.7rem">Nilai adalah rata-rata GA, SA, dan Hybrid pada konfigurasi terbaik masing-masing. '
               f'Selisih akurasi dihitung terhadap KNN semua fitur pada nilai k yang sama.</div>')
    return "".join(out)


def render_dataset_scaling():
    ds_list, n_feat, common_k, agg, base_frames = _scaling_inputs()
    if len(ds_list) < 2:
        st.info("Perbandingan dataset memerlukan minimal dua dataset pada hasil eksperimen.")
        return
    ds_sorted = sorted(ds_list, key=lambda d: n_feat[d])
    html(f'<div class="cs">Setiap titik adalah <b>konfigurasi terbaik</b> (fitness validasi terendah, rata-rata 5 seed) pada algoritma, skenario, dan dataset tersebut. '
         f'Garis baseline memakai KNN semua fitur pada nilai k yang sama dengan konfigurasi terbaik itu. '
         f'Sumbu x memakai skala log karena jumlah fitur berbeda sangat jauh.</div>')

    _dcol = {"WDBC": "#030712", "SPECTF": "#1F6F85", "Leukemia": "#12A3A7"}
    cards = []
    for d in ds_sorted:
        info = DATASET_INFO[d]
        col = _dcol.get(d, "#030712")
        tiles = (
            f'<div class="dpt"><b>{info["features"]:,}</b><span>Fitur</span></div>'
            f'<div class="dpt"><b>{info["samples"]}</b><span>Sampel</span></div>'
            f'<div class="dpt"><b>{info["features"] / info["samples"]:.2f}</b><span>Fitur / sampel</span></div>'
            f'<div class="dpt"><b>{MICC_KEEP[d]}</b><span>Setelah MICC</span></div>'
        )
        cards.append(
            f'<div class="dpc" style="--c:{col}"><div class="dph"><i></i><h4>{d}</h4><em>{info["short_tag"]}</em></div>'
            f'<div class="dpg">{tiles}</div><p>{info["class_summary"]}</p></div>'
        )
    html('<div class="card"><div class="card-h"><h3>Dataset Profile</h3><span>diurutkan dari fitur paling sedikit</span></div>'
         f'<div class="dpwrap">{"".join(cards)}</div></div>')

    tq, ts, tc = st.tabs(["Quality", "Subset Size", "Compute Cost"])
    with tq:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            _scaling_chart(agg, n_feat, "accuracy", "Akurasi test (%)", "Akurasi test vs jumlah fitur",
                           "Garis putus-putus = KNN tanpa seleksi fitur (jika baseline tersedia)", scale=100,
                           base_frames=base_frames, key="sc_acc")
        with c2:
            _scaling_chart(agg, n_feat, "f1_macro", "F1-Macro test", "F1-Macro test vs jumlah fitur",
                           "F1-Macro memperhitungkan kelas minoritas", base_frames=base_frames, key="sc_f1")
        try:
            _q = agg.groupby("dataset")["accuracy"].mean()
            meaning("Rata-rata akurasi test konfigurasi terbaik per dataset: " + ", ".join(f"{d} {_q[d] * 100:.1f}%" for d in ds_sorted if d in _q.index)
                    + ". Garis yang sejajar dengan baseline berarti seleksi fitur tidak merugikan akurasi.")
        except Exception:
            pass
    with ts:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            _scaling_chart(agg, n_feat, "n_selected", "Fitur terpilih", "Jumlah fitur terpilih vs jumlah fitur",
                           "Skala log pada sumbu y", log_y=True, key="sc_sel")
        with c2:
            _scaling_chart(agg, n_feat, "feature_reduction_pct", "Reduksi fitur (%)", "Persentase reduksi fitur",
                           "Dihitung terhadap jumlah fitur asli sebelum MICC", key="sc_red")
        try:
            _q = agg.groupby("dataset")["feature_reduction_pct"].mean()
            meaning("Rata-rata fitur yang dibuang pada konfigurasi terbaik: " + ", ".join(f"{d} {_q[d]:.0f}%" for d in ds_sorted if d in _q.index)
                    + ". Makin besar angkanya, makin ringkas model akhirnya.")
        except Exception:
            pass
    with tc:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            _scaling_chart(agg, n_feat, "runtime_seconds", "Waktu (detik)", "Waktu komputasi vs jumlah fitur",
                           "Skala log pada sumbu y", log_y=True, key="sc_rt")
        with c2:
            if "n_evaluations" in agg.columns:
                _scaling_chart(agg, n_feat, "n_evaluations", "Jumlah evaluasi fitness", "Anggaran evaluasi vs jumlah fitur",
                               "Seberapa banyak model KNN dilatih per run", log_y=True, key="sc_ev")
            else:
                st.info("Jumlah evaluasi belum tercatat pada hasil ini. Jalankan ulang eksperimen dengan notebook versi terbaru.")
        try:
            _q = agg.groupby("dataset")["runtime_seconds"].mean()
            _o = [d for d in ds_sorted if d in _q.index]
            meaning("Rata-rata waktu konfigurasi terbaik: " + ", ".join(f"{d} {_q[d]:.1f} s" for d in _o)
                    + f". Dataset terbesar sekitar {_q[_o[-1]] / max(_q[_o[0]], 1e-9):.1f}× waktu dataset terkecil, karena tiap evaluasi KNN memproses lebih banyak fitur.")
        except Exception:
            pass

    html(f'<div class="card"><div class="card-h"><h3>Key Differences</h3><span>dihitung dari data eksperimen</span></div>'
         f'{_scaling_story(agg, ds_sorted, base_frames)}</div>')

    show = agg.copy()
    show["Dataset"] = show["dataset"]
    show["Skenario"] = show["scenario"].map(SCEN_NAME)
    show["Algoritma"] = show["algorithm"].map(ALG_SHORT)
    ren = {"n_features": "Fitur asli", "accuracy": "Akurasi", "f1_macro": "F1-Macro", "n_selected": "Fitur terpilih",
           "feature_reduction_pct": "Reduksi (%)", "runtime_seconds": "Waktu (s)", "fitness_validation": "Fitness val.",
           "n_evaluations": "Evaluasi", "runs": "Seed"}
    cols = ["Dataset", "Fitur asli", "Skenario", "Algoritma"] + [v for k, v in ren.items() if k in show.columns and k != "n_features"]
    show = show.rename(columns=ren)
    show["_o"] = show["Dataset"].map({d: i for i, d in enumerate(ds_sorted)})
    show = show.sort_values(["Skenario", "Algoritma", "_o"])[cols].round(4)
    with st.expander("Lihat tabel lengkap"):
        table(show)



# ═════════════════════════════════════════════════════════════════════════════
# Halaman: KEY TAKEAWAYS (kesimpulan dihitung dari seluruh hasil eksperimen)
# ═════════════════════════════════════════════════════════════════════════════
def _mean_by(df, col, by):
    return df.groupby(by)[col].mean()


def _take(big, unit, title, text, dark=False):
    cls = "take dark" if dark else "take"
    return f'<div class="{cls}"><div class="big">{big}<small>{unit}</small></div><h4>{title}</h4><p>{text}</p></div>'


def _kcard(n, tag, big, unit, title, text, tone="light"):
    u = f"<small>{unit}</small>" if unit else ""
    return (f'<div class="kc {tone}"><div class="kc-top"><span class="kn">{n}</span><span class="kt">{tag}</span></div>'
            f'<div class="kbig">{big}{u}</div><h4>{title}</h4><p>{text}</p></div>')


def _level_txt(c, v):
    return f"k = {v}" if c == "k" else param_text(c, v)


def _sens_rows(alg):
    g = SUMM[SUMM["algorithm"] == alg]
    out = []
    for c in list(PARAM_ORDER[alg]) + ["k"]:
        if c not in g.columns:
            continue
        m = g.groupby(c)[CRIT].mean().dropna()
        if len(m) < 2:
            continue
        out.append(dict(col=c, label=("Jumlah tetangga (k)" if c == "k" else PARAM_INFO[c][0]), spread=float(m.max() - m.min()),
                        best=_level_txt(c, m.idxmin()), bestv=float(m.min()), worst=_level_txt(c, m.idxmax()), worstv=float(m.max())))
    return sorted(out, key=lambda r: -r["spread"])


_KT_CSS = """<style>
[data-testid="stMain"]:has(.ktk) .page-h{padding:1rem 1.5rem!important;margin:0 0 .7rem!important}
[data-testid="stMain"]:has(.ktk) .page-h .eyebrow{font-size:.78rem!important;padding:.3rem .7rem!important;margin-bottom:.4rem!important}
[data-testid="stMain"]:has(.ktk) .page-h h1{font-size:1.9rem!important;margin:0!important;line-height:1.1!important}
[data-testid="stMain"]:has(.ktk) .sec-h{margin:1.1rem 0 .55rem!important}
[data-testid="stMain"]:has(.ktk) .sec-h h2{font-size:1.2rem!important}
[data-testid="stMain"]:has(.ktk) .sec-h p{font-size:.88rem!important;margin:.15rem 0 0!important}
[data-testid="stMain"]:has(.ktk) .sec-h .nm{width:24px;height:24px;font-size:.72rem}
[data-testid="stMain"]:has(.ktk) .khero{padding:1.1rem 1.5rem!important;gap:1.1rem;margin-bottom:.8rem;border-radius:22px!important}
[data-testid="stMain"]:has(.ktk) .khero .ey{font-size:.76rem!important;padding:.28rem .7rem!important;margin-bottom:.5rem}
[data-testid="stMain"]:has(.ktk) .khero h1{font-size:clamp(1.35rem,2.4vw,1.8rem)!important;line-height:1.12!important;letter-spacing:-.02em!important;margin:0 0 .5rem!important;max-width:none!important}
[data-testid="stMain"]:has(.ktk) .khero p{font-size:.86rem!important;line-height:1.5!important}
[data-testid="stMain"]:has(.ktk) .khr{gap:.4rem}
[data-testid="stMain"]:has(.ktk) .kst{padding:.4rem .8rem;border-radius:16px!important}
[data-testid="stMain"]:has(.ktk) .kst b{font-size:1.25rem}
[data-testid="stMain"]:has(.ktk) .kst span{font-size:.78rem}
[data-testid="stMain"]:has(.ktk) .kgrid,[data-testid="stMain"]:has(.ktk) .pgrid,[data-testid="stMain"]:has(.ktk) .sgrid{gap:.7rem}
[data-testid="stMain"]:has(.ktk) .kc{padding:.8rem 1rem .9rem;border-radius:18px}
[data-testid="stMain"]:has(.ktk) .kc,[data-testid="stMain"]:has(.ktk) .pcard{min-height:0!important}
[data-testid="stMain"]:has(.ktk) .kc-top{margin-bottom:.4rem}
[data-testid="stMain"]:has(.ktk) .kc .kn{width:1.35rem;height:1.35rem;font-size:.72rem}
[data-testid="stMain"]:has(.ktk) .kc .kt{font-size:.68rem}
[data-testid="stMain"]:has(.ktk) .kc .kbig{font-size:1.55rem}
[data-testid="stMain"]:has(.ktk) .kc .kbig small{font-size:.8rem}
[data-testid="stMain"]:has(.ktk) .kc h4{font-size:.9rem;margin:.4rem 0 .2rem}
[data-testid="stMain"]:has(.ktk) .kc p{font-size:.8rem;line-height:1.45}
[data-testid="stMain"]:has(.ktk) .pcard{padding:.7rem 1rem;border-radius:18px}
[data-testid="stMain"]:has(.ktk) .pcard .pname{font-size:.82rem}
[data-testid="stMain"]:has(.ktk) .pcard .pbig{font-size:1.55rem;margin:.1rem 0}
[data-testid="stMain"]:has(.ktk) .pcard .plab{font-size:.78rem;line-height:1.4}
[data-testid="stMain"]:has(.ktk) .pcard .pfoot{font-size:.76rem;margin-top:.4rem;padding-top:.4rem}
[data-testid="stMain"]:has(.ktk) .card{padding:.9rem 1.1rem!important;margin-bottom:.6rem}
[data-testid="stMain"]:has(.ktk) .card-h{margin-bottom:.45rem}
[data-testid="stMain"]:has(.ktk) .card-h h3{font-size:1rem!important}
[data-testid="stMain"]:has(.ktk) .card-h>span,[data-testid="stMain"]:has(.ktk) .card .small{font-size:.78rem}
[data-testid="stMain"]:has(.ktk) .srow{padding:.35rem 0}
[data-testid="stMain"]:has(.ktk) .srow .sl{font-size:.8rem;margin-bottom:.2rem}
[data-testid="stMain"]:has(.ktk) .srow .sn{font-size:.72rem}
[data-testid="stMain"]:has(.ktk) .tips{gap:.1rem 1.1rem;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
[data-testid="stMain"]:has(.ktk) .tips li{padding:.3rem 0;gap:.6rem}
[data-testid="stMain"]:has(.ktk) .tips .tn{flex-basis:1.4rem;height:1.4rem;font-size:.74rem}
[data-testid="stMain"]:has(.ktk) .tips b{font-size:.86rem}
[data-testid="stMain"]:has(.ktk) .tips p{font-size:.78rem;line-height:1.45}
[data-testid="stMain"]:has(.ktk) .ftbl th{padding:.4rem .6rem;font-size:.76rem}
[data-testid="stMain"]:has(.ktk) .ftbl td{padding:.4rem .6rem;font-size:.82rem;line-height:1.3}
[data-testid="stMain"]:has(.ktk) .ftbl .sub{font-size:.72rem}
[data-testid="stMain"]:has(.ktk) div[class*="st-key-nextstep"]{padding:.7rem 1.4rem;margin-top:1.5rem}
</style><div class="ktk" style="display:none"></div>"""


def _id(x, nd=4):
    return f"{x:.{nd}f}".replace(".", ",")


def _join_id(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " dan " + items[-1]


def _win_summary():
    """Pemenang fitness per dataset (konfigurasi terbaik tiap metode, dari kedua skenario)."""
    bt = _best_per_method()
    low = bt.loc[bt.groupby("dataset")[CRIT].idxmin()]
    cnt = low["algorithm"].value_counts()
    top, n, nd = cnt.index[0], int(cnt.iloc[0]), len(low)
    won = [d for d in DATASETS if d in set(low[low["algorithm"] == top]["dataset"])]
    rest = []
    for r in low[low["algorithm"] != top].itertuples():
        gap = round(float(bt[(bt["dataset"] == r.dataset) & (bt["algorithm"] == top)][CRIT].min()), 4) - round(float(r.fitness_validation), 4)
        rest.append((r.dataset, r.algorithm, gap))
    parts = []
    for d, a, gap in rest:
        if gap < 0.002:
            parts.append(f"praktis setara dengan {ALG_SHORT[a]} pada {d} (selisih {_id(gap)})")
        else:
            parts.append(f"{ALG_SHORT[a]} unggul pada {d} (selisih {_id(gap)})")
    where = "semua dataset" if n == nd else _join_id(won)
    text = f"{where}" + (", dan " + _join_id(parts) if parts and n < nd and rest and all(g < 0.002 for _, _, g in rest) else ("; " + _join_id(parts) if parts else ""))
    hi = bt.loc[bt.groupby("dataset")["accuracy"].idxmax()]
    return dict(bt=bt, low=low, top=top, n=n, nd=nd, won=won, text=text, hi=hi)


def page_conclusion():
    html(_KT_CSS)
    page_header("Key Takeaways", "")
    bt = _best_per_method()
    if bt.empty:
        st.info("Belum ada hasil untuk disimpulkan.")
        return
    best_ds = bt.sort_values(CRIT).groupby("dataset", as_index=False).head(1).set_index("dataset")
    best_ds = best_ds.loc[[d for d in DATASETS if d in best_ds.index]]
    mean_red = float(best_ds["feature_reduction_pct"].mean())
    deltas = []
    delta_names = []
    for d, r in best_ds.iterrows():
        b = _baseline_acc(d, int(r["k"]))
        if b is not None:
            deltas.append((r["accuracy"] - b) * 100)
            delta_names.append(d)
    per_ds = ", ".join(f"{n} {v:+.1f}" for n, v in zip(delta_names, deltas))
    d_mean = float(np.mean(deltas)) if deltas else None
    wins = best_ds["algorithm"].value_counts()
    top_alg = wins.index[0]
    # Semua angka di halaman ini dihitung dari konfigurasi terbaik (fitness validasi terendah, rata-rata 5 seed).
    fit_alg = _mean_by(bt, CRIT, "algorithm")
    rt_alg = _mean_by(bt, "runtime_seconds", "algorithm")
    n_d = len(best_ds)
    # Pemenang ditentukan per dataset (konfigurasi terbaik tiap metode dari kedua skenario).
    _bs = _best_by_scenario()
    _ws = _win_summary()
    top_sc, n_top_sc, n_cmb, win_txt = _ws["top"], _ws["n"], _ws["nd"], _ws["text"]
    _hi, _low = _ws["hi"], _ws["low"]
    _mism = [d for d in DATASETS if d in set(_hi["dataset"]) and
             _hi[_hi["dataset"] == d]["algorithm"].iloc[0] != _low[_low["dataset"] == d]["algorithm"].iloc[0]]
    fit_note = "Fitness = 0,8 × galat klasifikasi + 0,2 × proporsi fitur terpilih, sehingga fitness terendah belum tentu berarti akurasi atau metrik lain yang tertinggi."
    if _mism:
        _a = _hi[_hi["dataset"].isin(_mism)]
        _al = _a["algorithm"].value_counts().index[0]
        _ds_a = [d for d in _mism if _hi[_hi["dataset"] == d]["algorithm"].iloc[0] == _al]
        _big = max(_ds_a, key=lambda d: DATASET_INFO[d]["features"])
        _n1 = float(_hi[_hi["dataset"] == _big]["n_selected"].iloc[0]); _n2 = float(_low[_low["dataset"] == _big]["n_selected"].iloc[0])
        if _n1 > _n2:
            fit_note += (f" <b>{ALG_SHORT[_al]}</b> meraih akurasi tertinggi pada {_join_id(_ds_a)}, tetapi dengan fitur terpilih yang lebih banyak "
                         f"({_big} {_n1:.0f} vs {_n2:.0f} fitur).")
    exc_txt = ""

    if d_mean is None:
        acc_txt = "Akurasi dibandingkan KNN dengan semua fitur akan muncul setelah baseline dijalankan."
        acc_chip = ("—", "akurasi vs semua fitur")
    elif min(deltas) < -0.5 and max(deltas) > 0.5:
        acc_txt = f"Akurasi dibanding KNN dengan semua fitur tetap terjaga (poin per dataset: {per_ds}): hanya turun tipis pada dataset berdimensi kecil, dan naik jelas pada dataset berdimensi sangat tinggi."
        acc_chip = ("Terjaga", "akurasi vs semua fitur")
    elif d_mean >= 0.5:
        acc_txt = f"Akurasi naik rata-rata <b>{d_mean:+.1f} poin</b> dibanding KNN dengan semua fitur (poin per dataset: {per_ds})."
        acc_chip = (f"{d_mean:+.1f}", "poin akurasi vs semua fitur")
    elif d_mean > -0.5:
        acc_txt = f"Akurasi nyaris sama ({d_mean:+.1f} poin) dibanding KNN dengan semua fitur (poin per dataset: {per_ds})."
        acc_chip = (f"{d_mean:+.1f}", "poin akurasi vs semua fitur")
    else:
        acc_txt = f"Akurasi berubah {d_mean:+.1f} poin dibanding KNN dengan semua fitur (poin per dataset: {per_ds}), harga yang wajar untuk model yang jauh lebih ringkas."
        acc_chip = (f"{d_mean:+.1f}", "poin akurasi vs semua fitur")

    # ── Hero ──
    html(f'<div class="khero"><div class="khl"><span class="ey">The Short Version</span>'
         f'<h1>Seleksi fitur membuang rata-rata <em>{mean_red:.0f}%</em> fitur dengan akurasi yang tetap terjaga.</h1>'
         f'<p>{acc_txt} <b>{ALG_NAME[top_sc]}</b> mencapai fitness terendah pada {win_txt}. '
         f'Karena fitness menggabungkan galat klasifikasi dan jumlah fitur, metode dengan fitness terendah belum tentu punya akurasi atau metrik lain yang tertinggi.</p></div>'
         f'<div class="khr"><div class="kst"><b>{mean_red:.0f}%</b><span>fitur dibuang</span></div>'
         f'<div class="kst"><b>{acc_chip[0]}</b><span>{acc_chip[1]}</span></div>'
         f'<div class="kst"><b>{n_top_sc}/{n_cmb}</b><span>dataset fitness terendah: {ALG_SHORT[top_sc]}</span></div></div></div>')

    # ── Key findings (grid, tinggi sama) ──
    cards = []
    cards.append(_kcard(1, "Fitur", f"{mean_red:.0f}", "% dibuang", "Less is more",
                        "Pada solusi terbaik tiap dataset, sebagian besar fitur ternyata tidak diperlukan. " + acc_txt, tone="dark"))
    fa = ", ".join(f"{ALG_SHORT[a]} {fit_alg[a]:.4f}" for a in ALG_KEYS if a in fit_alg.index)
    cards.append(_kcard(2, "Metode", ALG_SHORT[top_sc], "", "Best method by fitness",
                        f"Fitness validasi terendah pada <b>{win_txt}</b>. Rata-rata fitness konfigurasi terbaik (makin kecil makin baik): {fa}. {fit_note}"))
    if {"Hybrid_GA_SA", "GA", "SA"} <= set(rt_alg.index):
        r1 = rt_alg["Hybrid_GA_SA"] / max(rt_alg["GA"], 1e-9)
        r2 = rt_alg["Hybrid_GA_SA"] / max(rt_alg["SA"], 1e-9)
        gain_ga = fit_alg["GA"] - fit_alg["Hybrid_GA_SA"]
        gain_sa = fit_alg["SA"] - fit_alg["Hybrid_GA_SA"]
        _pd = bt.pivot(index="dataset", columns="algorithm", values=CRIT)
        _nh = int((_pd["Hybrid_GA_SA"] < _pd["GA"]).sum()) if {"Hybrid_GA_SA", "GA"} <= set(_pd.columns) else 0
        if gain_ga > 0.005 and gain_sa > 0.005:
            worth = (f"dan fitness konfigurasi terbaiknya lebih baik dari GA (selisih {gain_ga:.4f}) maupun SA (selisih {gain_sa:.4f}). "
                     f"Dibanding GA, Hybrid unggul di {_nh} dari {len(_pd)} dataset, jadi keunggulannya bergantung dataset")
        elif gain_ga > 0 and gain_sa > 0:
            worth = (f"dengan fitness konfigurasi terbaik hanya sedikit lebih baik dari GA (selisih {gain_ga:.4f}) dan jauh lebih baik dari SA (selisih {gain_sa:.4f}), "
                     "jadi tambahan waktunya perlu ditimbang")
        else:
            worth = "tetapi hasilnya tidak selalu lebih baik, jadi tambahan waktu itu belum tentu sepadan"
        cards.append(_kcard(3, "Biaya", f"{r1:.1f}", "× lebih lama dari GA", "Hybrid costs more",
                            f"Pada konfigurasi terbaik, waktu Hybrid {r1:.1f}× GA dan {r2:.1f}× SA, {worth}."))
    sc = _bs.groupby("scenario").agg(fit=(CRIT, "mean"), sel=("n_selected", "mean"), rt=("runtime_seconds", "mean"))
    if {"direct", "MICC_CLUSTER"} <= set(sc.index):
        speed = sc.loc["direct", "rt"] / max(sc.loc["MICC_CLUSTER", "rt"], 1e-9)
        fd = sc.loc["direct", "fit"] - sc.loc["MICC_CLUSTER", "fit"]
        verdict = "lebih baik" if fd > 0.002 else ("hampir sama" if fd > -0.002 else "sedikit lebih buruk")
        cards.append(_kcard(4, "Skenario", f"{speed:.1f}", "× lebih cepat", "Filter first (MICC)",
                            f"Menyaring fitur dengan MICC dulu membuat pencarian {speed:.1f}× lebih cepat pada konfigurasi terbaik, dengan kualitas fitness {verdict} dibanding mencari dari semua fitur."))
    _gm = GROUPS[GROUPS["algorithm"].isin(["GA", "Hybrid_GA_SA"]) & GROUPS["p_mode"].notna()]
    md = _gm.sort_values(CRIT).groupby(["dataset", "scenario", "algorithm", "p_mode"], as_index=False).head(1).groupby("p_mode")[CRIT].mean()
    if {"fixed", "adaptive"} <= set(md.index):
        dd = md["fixed"] - md["adaptive"]
        if abs(dd) < 0.002:
            t_ = "Peluang crossover dan mutasi yang adaptif tidak membuat perbedaan berarti dibanding yang tetap."
            big_ = "≈ 0"
        elif dd > 0:
            t_ = "Peluang crossover dan mutasi yang adaptif menghasilkan fitness yang lebih baik dibanding yang tetap."
            big_ = f"{dd:.3f}"
        else:
            t_ = "Peluang crossover dan mutasi yang tetap justru sedikit lebih baik dibanding yang adaptif."
            big_ = f"{-dd:.3f}"
        cards.append(_kcard(5, "Parameter", big_, "selisih fitness", "Adaptive vs fixed", t_ + f" (fixed {md['fixed']:.4f}, adaptive {md['adaptive']:.4f})."))
    nf = {d: DATASET_INFO[d]["features"] for d in DATASETS}
    small, large = min(nf, key=nf.get), max(nf, key=nf.get)
    rt_sc = _bs.groupby(["dataset", "scenario"])["runtime_seconds"].mean()
    if small != large and (small, "direct") in rt_sc.index and (large, "direct") in rt_sc.index:
        rd_ = rt_sc[(large, "direct")] / max(rt_sc[(small, "direct")], 1e-9)
        txt_ = (f"{large} punya {nf[large]:,} fitur versus {nf[small]:,} pada {small}. Saat mencari dari semua fitur, waktu pencarian "
                f"{rd_:.1f}× lebih lama")
        if (small, "MICC_CLUSTER") in rt_sc.index and (large, "MICC_CLUSTER") in rt_sc.index:
            rm_ = rt_sc[(large, "MICC_CLUSTER")] / max(rt_sc[(small, "MICC_CLUSTER")], 1e-9)
            txt_ += f". Dengan MICC + Clustering rasionya hanya {rm_:.1f}×, karena MICC lebih dulu memangkas {large} menjadi {MICC_KEEP[large]:,} fitur"
        cards.append(_kcard(6, "Dimensi", f"{rd_:.1f}", f"× waktu ({large} vs {small})", "More features, more time", txt_ + "."))
    section("Key Findings", "Enam temuan utama dari seluruh eksperimen.")
    html('<div class="kgrid">' + "".join(cards) + '</div>')

    # ── Parameters matter ──
    section("Parameters Matter", "Parameter berbeda, hasil berbeda. Memilih setelan dengan cermat menentukan kualitas solusi.")
    cfg = SUMM.groupby(["dataset", "algorithm", "config_id"]).agg(fit=(CRIT, "mean"), acc=("accuracy", "mean")).reset_index()
    rng_cards = []
    for a in ALG_KEYS:
        ca = cfg[cfg["algorithm"] == a]
        if ca.empty:
            continue
        per = ca.groupby("dataset").agg(acc_lo=("acc", "min"), acc_hi=("acc", "max"), fit_lo=("fit", "min"), fit_hi=("fit", "max"))
        per["rng"] = (per["acc_hi"] - per["acc_lo"]) * 100
        per["ratio"] = per["fit_hi"] / per["fit_lo"].clip(lower=1e-9)
        wd = per["rng"].idxmax()
        rng_cards.append(
            f'<div class="pcard" style="--c:{ALG_COLOR[a]}"><div class="pname">{ALG_SHORT[a]}</div>'
            f'<div class="pbig">{per["rng"].max():.1f}<small> poin</small></div>'
            f'<div class="plab">selisih akurasi antara setelan terbaik dan terburuk, terbesar di {wd}</div>'
            f'<div class="pfoot">Fitness setelan terburuk rata-rata <b>{per["ratio"].mean():.1f}×</b> lebih besar dari setelan terbaik.</div></div>')
    html('<div class="pgrid">' + "".join(rng_cards) + '</div>')

    sens = {a: _sens_rows(a) for a in ALG_KEYS}
    gmax = max([r["spread"] for rows_ in sens.values() for r in rows_] + [1e-9])
    blocks = []
    for a in ALG_KEYS:
        rs = sens[a]
        if not rs:
            continue
        li = ""
        for r in rs:
            w = max(4, r["spread"] / gmax * 100)
            li += (f'<div class="srow"><div class="sl"><b>{r["label"]}</b><span>Δ {r["spread"]:.4f}</span></div>'
                   f'<div class="sbar"><i style="width:{w:.0f}%;background:{ALG_COLOR[a]}"></i></div>'
                   f'<div class="sn">Terbaik <b>{r["best"]}</b> ({r["bestv"]:.4f}) · terburuk {r["worst"]} ({r["worstv"]:.4f})</div></div>')
        blocks.append(f'<div class="card sens"><div class="card-h"><h3><span class="dotc" style="background:{ALG_COLOR[a]}"></span>{ALG_NAME[a]}</h3></div>{li}</div>')
    html('<div class="card" style="margin-bottom:.9rem"><div class="card-h"><h3>Which Parameter Moves the Result Most?</h3><span>selisih rata-rata fitness validasi antar nilai parameter</span></div>'
         '<p class="small" style="margin:0">Bar lebih panjang berarti parameter itu lebih berpengaruh. Nilai dalam kurung adalah rata-rata fitness (makin kecil makin baik).'
         + (" Paling berpengaruh: " + "; ".join(f"{ALG_SHORT[a]} → <b>{sens[a][0]['label']}</b>" for a in ALG_KEYS if sens.get(a)) + ".") + '</p></div>')
    html('<div class="sgrid">' + "".join(blocks) + '</div>')

    sd_seed = SUMM.groupby(["dataset", "scenario", "algorithm", "config_id", "k"])["accuracy"].std().mean() * 100
    sd_fold = float(best_ds["accuracy_fsd"].mean() * 100) if "accuracy_fsd" in best_ds.columns and best_ds["accuracy_fsd"].notna().any() else None
    diff_cfg = len({(r["algorithm"], r["config_id"]) for _, r in best_ds.reset_index().iterrows()})
    tips = [
        ("Pilih lewat validation, bukan test", "Setelan terbaik dipilih dari fitness validasi (CV dalam). Lipatan uji luar hanya untuk laporan akhir, supaya hasilnya tidak terlalu optimistis."),
        ("Jangan satu setelan untuk semua dataset", f"Setelan terbaik tiap dataset berbeda (lihat kolom Setelan pada tabel di bawah). Dataset baru perlu dicoba beberapa kombinasi."),
        ("Perhatikan parameter paling berpengaruh dulu", "Mulai dari parameter dengan bar terpanjang di atas. Parameter yang pengaruhnya kecil tidak perlu dituning habis-habisan."),
        ("Ulangi dengan beberapa seed", f"Satu setelan yang sama bisa berbeda hasil antar seed (simpangan baku akurasi rata-rata {sd_seed:.1f} poin)." + (f" Akurasi juga berubah antar lipatan uji (SD {sd_fold:.1f} poin pada solusi terpilih), jadi selisih yang lebih kecil dari itu tidak bermakna." if sd_fold is not None else "") + " Jangan menyimpulkan dari satu run."),
        ("Timbang biaya waktu", "Setelan dengan populasi, generasi, atau langkah lebih besar biasanya lebih lama. Cek apakah selisih hasilnya sepadan."),
    ]
    tl = "".join(f'<li><span class="tn">{i + 1}</span><div><b>{t}</b><p>{d}</p></div></li>' for i, (t, d) in enumerate(tips))
    html(f'<div class="card" style="margin-top:.9rem"><div class="card-h"><h3>Choosing Parameters Carefully</h3></div><ul class="tips">{tl}</ul></div>')

    # ── Tabel pemenang per dataset ──
    section("Best Result per Dataset", "Pemenang dipilih dari fitness validasi terendah (sama dengan tag 'terpilih' di Quick Results pada Overview), lalu diuji pada lipatan uji luar (rata-rata ± simpangan baku 5 lipatan). Karena dipilih dari fitness (galat klasifikasi dan jumlah fitur), akurasi uji-nya tidak selalu yang tertinggi.")
    rows = []
    for d, r in best_ds.iterrows():
        b = _baseline_acc(d, int(r["k"]))
        bt_ = f"{b * 100:.1f}%" if b is not None else "—"
        bf = _baseline_metric(d, int(r["k"]), "f1_macro")
        bf_ = f"{bf:.3f}" if bf is not None else "—"
        ba = _baseline_metric(d, int(r["k"]), "roc_auc")
        ba_ = f"{ba:.3f}" if ba is not None else "—"
        a = r["algorithm"]
        rows.append(f'<tr><td><b>{d}</b><div class="sub">{DS_EMOJI_FREE_TAG[d]}</div></td>'
                    f'<td><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:{ALG_COLOR[a]};margin-right:.45rem"></span><b>{ALG_SHORT[a]}</b></td>'
                    f'<td><span class="cfgchip">{cfg_name(r["config_id"])}</span> <span class="cfgchip">k = {int(r["k"])}</span><div class="sub">{SCEN_NAME[r["scenario"]]}</div></td>'
                    f'<td><b>{r["fitness_validation"]:.4f}</b></td>'
                    f'<td><b>{r["accuracy"] * 100:.1f}%</b>{_sd_span(r.get("accuracy_fsd"))}<div class="sub">semua fitur: {bt_}</div></td>'
                    f'<td><b>{r["f1_macro"]:.3f}</b>{_sd_span(r.get("f1_macro_fsd"), 1.0, 3)}<div class="sub">semua fitur: {bf_}</div></td>'
                    f'<td><b>{_f3(r.get("roc_auc"))}</b>{_sd_span(r.get("roc_auc_fsd"), 1.0, 3)}<div class="sub">semua fitur: {ba_}</div></td>'
                    f'<td>{r["n_selected"]:.0f} dari {DATASET_INFO[d]["features"]:,}<div class="sub">{r["feature_reduction_pct"]:.1f}% dibuang</div></td></tr>')
    html('<div class="card" style="overflow-x:auto"><table class="ftbl"><thead><tr><th>Dataset</th><th>Best method</th><th>Setelan</th><th>Fitness validasi</th><th>Test accuracy</th><th>Test F1-macro</th><th>Test ROC-AUC</th><th>Features kept</th></tr></thead>'
         f'<tbody>{"".join(rows)}</tbody></table></div>')

    # ── Rekomendasi ──
    section("When to Use What", "Panduan singkat memilih metode berdasarkan temuan di atas.")
    fast_alg = min(rt_alg.index, key=lambda a: rt_alg[a])
    low_alg = min(fit_alg.index, key=lambda a: fit_alg[a])
    nuance = ""
    if low_alg != top_sc:
        nuance = (f" Catatan: <b>{ALG_SHORT[top_sc]}</b> memiliki fitness terendah pada {n_top_sc} dari {n_cmb} dataset, "
                  "jadi selisih keduanya kecil dan bergantung dataset.")
    big_d = max(DATASETS, key=lambda d: DATASET_INFO[d]["features"])
    sa_ = _bs[_bs["dataset"] == big_d].groupby("scenario")["accuracy"].mean()
    ev = ""
    if {"direct", "MICC_CLUSTER"} <= set(sa_.index):
        ev = f" Pada {big_d}, akurasi test konfigurasi terbaik (rata-rata tiga metode) naik dari {sa_['direct'] * 100:.1f}% (semua fitur langsung) menjadi {sa_['MICC_CLUSTER'] * 100:.1f}% (MICC + Clustering)."
    recs = [
        ("Butuh cepat", f"Pakai <b>{ALG_SHORT[fast_alg]}</b>, waktu konfigurasi terbaiknya paling singkat ({rt_alg.min():.1f} detik). Saring dulu dengan MICC kalau fiturnya ribuan."),
        ("Butuh hasil terbaik", f"Pilih <b>{ALG_SHORT[low_alg]}</b> (fitness konfigurasi terbaik terendah, {fit_alg.min():.4f}), lalu cek kombinasi parameter terbaik di halaman Results.{nuance}"),
        ("Fitur sangat banyak", f"Jangan langsung mencari dari semua fitur. Kombinasikan filter MICC dengan metaheuristic supaya ruang pencarian mengecil lebih dulu.{ev}"),
    ]
    html('<div class="kgrid">' + "".join(f'<div class="kc light rec"><h4>{t}</h4><p>{d}</p></div>' for t, d in recs) + '</div>')

# ══════════════════════════════════════════════════════════════════
# Halaman: METHODOLOGY (diagram alir tiap metode + protokol eksperimen)
# ══════════════════════════════════════════════════════════════════
_FC_ACC = {"GA": ("#030712", "#F1EAFF"), "SA": ("#1F6F85", "#EAF8FC"), "Hybrid_GA_SA": ("#12A3A7", "#F1EAFF")}
_FC_DEC = ("#B8860B", "#FFF1CD")


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class _FC:
    """Pembuat diagram alir SVG kecil: kotak proses, keputusan, terminal, panah beranimasi."""

    def __init__(self, uid: str, width: int, cx: int, algo: str):
        self.uid, self.W, self.cx = uid, width, cx
        self.acc, self.soft = _FC_ACC[algo]
        self.bg, self.o, self.edges = [], [], []
        self.y = 8

    # ── bentuk ──────────────────────────────────────────────
    def node(self, kind, title, sub=(), n=None, w=276, cx=None, y=None, h=None, accent=None, soft=None, dashed=False):
        cx = self.cx if cx is None else cx
        y = self.y if y is None else y
        acc, soft_c = accent or self.acc, soft or self.soft
        u = self.uid
        if kind == "term":
            h = h or 38
            w = min(w, 150)
            self.o.append(f'<rect x="{cx - w / 2}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" fill="url(#tg{u})" filter="url(#sh{u})"/>'
                          f'<text x="{cx}" y="{y + h / 2 + 5}" text-anchor="middle" font-size="14" font-weight="500" fill="#fff" letter-spacing=".3">{_esc(title)}</text>')
        elif kind == "dec":
            h = h or 96
            dw = w
            pts = f"{cx},{y} {cx + dw / 2},{y + h / 2} {cx},{y + h} {cx - dw / 2},{y + h / 2}"
            self.o.append(f'<polygon points="{pts}" fill="url(#dg{u})" stroke="{_FC_DEC[0]}" stroke-width="1.6" stroke-linejoin="round" filter="url(#sh{u})"/>')
            lines = [title] + list(sub)
            ty = y + h / 2 - (len(lines) - 1) * 8 + 4
            for i, t in enumerate(lines):
                self.o.append(f'<text x="{cx}" y="{ty + i * 16}" text-anchor="middle" font-size="{13.5 if i == 0 else 11.5}" '
                              f'font-weight="{800 if i == 0 else 700}" fill="{"#030712" if i == 0 else "#7A5A12"}">{_esc(t)}</text>')
        else:
            h = h or (28 + 17 * len(sub) + 12)
            x0 = cx - w / 2
            dash = ' stroke-dasharray="6 4"' if dashed else ""
            self.o.append(f'<rect x="{x0}" y="{y}" width="{w}" height="{h}" rx="16" fill="#fff" stroke="{acc}" stroke-opacity="{1 if dashed else .28}" stroke-width="{1.6 if dashed else 1.3}"{dash} filter="url(#sh{u})"/>')
            self.o.append(f'<rect x="{x0}" y="{y}" width="{w}" height="{h}" rx="16" fill="{soft_c}" fill-opacity=".55"/>')
            tx = x0 + (48 if n is not None else 22)
            self.o.append(f'<text x="{tx}" y="{y + 26}" font-size="14" font-weight="500" fill="#030712">{_esc(title)}</text>')
            for i, t in enumerate(sub):
                self.o.append(f'<text x="{tx}" y="{y + 44 + i * 17}" font-size="11.8" font-weight="500" fill="#4B5563">{_esc(t)}</text>')
        if n is not None:
            if kind == "dec":
                bx, by, bc = cx - w / 2 + 40, y + 16, _FC_DEC[0]
            elif kind == "term":
                bx = by = None
            else:
                bx, by, bc = cx - w / 2 + 28, y + 24, acc
            if bx is not None:
                self.o.append(f'<circle cx="{bx}" cy="{by}" r="12.5" fill="{bc}" stroke="#fff" stroke-width="2.4"/>'
                              f'<text x="{bx}" y="{by + 4.4}" text-anchor="middle" font-size="12" font-weight="500" fill="#fff">{n}</text>')
        d = dict(cx=cx, y=y, w=w, h=h, top=(cx, y), bot=(cx, y + h), left=(cx - w / 2, y + h / 2), right=(cx + w / 2, y + h / 2), cy=y + h / 2)
        return d

    def advance(self, node, gap=26):
        self.y = node["y"] + node["h"] + gap

    def lane(self, x0, y0, x1, y1, label, color):
        self.bg.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" rx="20" fill="{color}" fill-opacity=".06" '
                       f'stroke="{color}" stroke-opacity=".35" stroke-width="1.4"/>'
                       f'<rect x="{x0 + 12}" y="{y0 + 8}" width="{8 + 7.1 * len(label)}" height="22" rx="11" fill="{color}"/>'
                       f'<text x="{x0 + 12 + (8 + 7.1 * len(label)) / 2}" y="{y0 + 23}" text-anchor="middle" font-size="11.5" font-weight="500" fill="#fff">{_esc(label)}</text>')

    # ── panah ──────────────────────────────────────────────
    def arrow(self, pts, label=None, lx=None, ly=None):
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.edges.append(f'<path class="fcl" d="{d}" fill="none" stroke="#9CA3AF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#ar{self.uid})"/>')
        if label:
            lx = pts[0][0] + 10 if lx is None else lx
            ly = (pts[0][1] + pts[1][1]) / 2 if ly is None else ly
            tw = 8 + 7.2 * len(label)
            self.edges.append(f'<rect x="{lx - tw / 2}" y="{ly - 10}" width="{tw}" height="19" rx="9.5" fill="#fff" stroke="#D5DBEE"/>'
                              f'<text x="{lx}" y="{ly + 3.8}" text-anchor="middle" font-size="11.5" font-weight="500" fill="#030712">{_esc(label)}</text>')

    def down(self, a, b, label=None):
        self.arrow([a["bot"], (b["cx"], b["y"])] if a["cx"] == b["cx"] else [a["bot"], (a["cx"], (a["bot"][1] + b["y"]) / 2), (b["cx"], (a["bot"][1] + b["y"]) / 2), (b["cx"], b["y"])],
                   label, lx=a["cx"] + 24 if label else None)

    def svg(self, height=None):
        h = height or (self.y + 6)
        return (f'<div class="fcwrap"><svg viewBox="0 0 {self.W} {h}" xmlns="http://www.w3.org/2000/svg" role="img">'
                f'<defs><filter id="sh{self.uid}" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dx="0" dy="3" stdDeviation="3.5" flood-color="#171717" flood-opacity=".13"/></filter>'
                f'<linearGradient id="tg{self.uid}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{self.acc}"/><stop offset="1" stop-color="#6B7280"/></linearGradient>'
                f'<linearGradient id="dg{self.uid}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFF1CD"/><stop offset="1" stop-color="#FFE7B8"/></linearGradient>'
                f'<marker id="ar{self.uid}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">'
                f'<path d="M0,0 L10,5 L0,10 z" fill="#9CA3AF"/></marker></defs>'
                + "".join(self.bg) + "".join(self.edges) + "".join(self.o) + '</svg></div>')


def _diagram_ga() -> str:
    f = _FC("ga", 600, 215, "GA")
    s = f.node("term", "Start"); f.advance(s, 24)
    n1 = f.node("proc", "Initialize population", ["N kromosom × d bit acak", "(MICC: perwakilan cluster)"], n=1); f.advance(n1)
    n2 = f.node("proc", "Evaluate fitness", ["KNN (CV dalam 5×)", "0,8 × error + 0,2 × rasio fitur"], n=2); f.advance(n2, 28)
    n3 = f.node("dec", "Stop?", ["gen maks · stagnasi 10", "· fitness 0"], n=3, w=270, h=114); f.advance(n3, 30)
    n4 = f.node("proc", "Elitism", ["2 kromosom terbaik disalin utuh"], n=4); f.advance(n4, 22)
    n5 = f.node("proc", "Tournament selection ×2", ["3 peserta acak, fitness terkecil menang"], n=5); f.advance(n5, 22)
    n6 = f.node("proc", "Uniform crossover", ["tukar gen per posisi (peluang pc)"], n=6); f.advance(n6, 22)
    n7 = f.node("proc", "Bit-flip mutation", ["balik tiap bit dengan peluang pm"], n=7); f.advance(n7, 22)
    n8 = f.node("proc", "New generation", ["elite + anak = N individu"], n=8); f.advance(n8, 0)
    ox = 505
    n9 = f.node("proc", "Best mask", ["= subset fitur", "terpilih"], n=9, w=150, cx=ox, y=n3["cy"] - 36)
    e = f.node("term", "End", cx=ox, y=n9["y"] + n9["h"] + 26)
    f.down(s, n1); f.down(n1, n2); f.down(n2, n3)
    f.down(n3, n4, "Tidak"); f.down(n4, n5); f.down(n5, n6); f.down(n6, n7); f.down(n7, n8)
    f.arrow([n3["right"], n9["left"]], "Ya", lx=(n3["right"][0] + n9["left"][0]) / 2, ly=n3["cy"] - 14)
    f.arrow([n9["bot"], (e["cx"], e["y"])])
    f.arrow([n8["left"], (36, n8["cy"]), (36, n2["cy"]), n2["left"]], "ulang", lx=36, ly=(n8["cy"] + n2["cy"]) / 2)
    return f.svg(n8["y"] + n8["h"] + 10)


def _diagram_sa() -> str:
    f = _FC("sa", 620, 225, "SA")
    s = f.node("term", "Start"); f.advance(s, 24)
    n1 = f.node("proc", "Initial solution", ["1 mask acak", "(MICC: perwakilan cluster)"], n=1); f.advance(n1)
    n2 = f.node("proc", "Set temperature", ["T = T0, best = solusi awal"], n=2); f.advance(n2, 28)
    n3 = f.node("dec", "Continue?", ["T > Tf dan iterasi ≤ maks."], n=3, w=250); f.advance(n3, 30)
    n4 = f.node("proc", "Generate neighbor", ["balik tepat 1 bit acak"], n=4); f.advance(n4, 22)
    n5 = f.node("proc", "Evaluate neighbor", ["fitness KNN (CV dalam)"], n=5); f.advance(n5, 22)
    n6 = f.node("proc", "Compute Δ and P", ["Δ = f(neighbor) − f(current)", "P = exp(−10⁴·Δ / T)"], n=6); f.advance(n6, 28)
    n7 = f.node("dec", "Accept?", ["Δ ≤ 0 atau r < P"], n=7, w=220); f.advance(n7, 34)
    la = f.node("proc", "Accept", ["current ← neighbor"], w=150, cx=125, y=f.y)
    lb = f.node("proc", "Reject", ["current tetap"], w=150, cx=350, y=f.y, accent="#8D97B8", soft="#F8F5F1")
    f.y = la["y"] + la["h"] + 30
    n8 = f.node("proc", "Update best", ["simpan jika lebih baik dari best"], n=8); f.advance(n8, 22)
    n9 = f.node("proc", "Cool down", ["T ← T × cooling"], n=9); f.advance(n9, 0)
    ox = 530
    n10 = f.node("proc", "Best mask", ["= subset fitur", "terpilih"], n=10, w=150, cx=ox, y=n3["cy"] - 36)
    e = f.node("term", "End", cx=ox, y=n10["y"] + n10["h"] + 26)
    f.down(s, n1); f.down(n1, n2); f.down(n2, n3)
    f.down(n3, n4, "Ya"); f.down(n4, n5); f.down(n5, n6); f.down(n6, n7)
    f.arrow([n3["right"], n10["left"]], "Tidak", lx=(n3["right"][0] + n10["left"][0]) / 2 + 2, ly=n3["cy"] - 14)
    f.arrow([n10["bot"], (e["cx"], e["y"])])
    f.arrow([n7["left"], (la["cx"], n7["cy"]), (la["cx"], la["y"])], "Ya", lx=la["cx"], ly=n7["cy"] + 24)
    f.arrow([n7["right"], (lb["cx"], n7["cy"]), (lb["cx"], lb["y"])], "Tidak", lx=lb["cx"], ly=n7["cy"] + 24)
    my = la["y"] + la["h"] + 15
    f.arrow([la["bot"], (la["cx"], my), (n8["cx"], my), (n8["cx"], n8["y"])])
    f.arrow([lb["bot"], (lb["cx"], my), (n8["cx"], my)])
    f.down(n8, n9)
    f.arrow([n9["left"], (34, n9["cy"]), (34, n3["cy"]), n3["left"]], "ulang", lx=34, ly=(n9["cy"] + n3["cy"]) / 2)
    return f.svg(n9["y"] + n9["h"] + 10)


def _diagram_hy() -> str:
    f = _FC("hy", 640, 235, "Hybrid_GA_SA")
    SA_C = "#1F6F85"
    s = f.node("term", "Start"); f.advance(s, 24)
    n1 = f.node("proc", "MICC filter", ["skor = 0,9·MI − 0,1·PCC, ambil top-d", "(hanya skenario MICC + Clustering)"], n=1, dashed=True, h=70); f.advance(n1)
    n2 = f.node("proc", "Clustering initialization", ["4N kandidat → N cluster", "wakil = anggota terbaik tiap cluster"], n=2); f.advance(n2, 40)
    lane_y0 = f.y - 12
    f.y = lane_y0 + 30
    n3 = f.node("proc", "SA on every agent", ["tiap agen: SA sa_iters langkah", "(T0, cooling, Tf = 0,01)"], n=3, accent=SA_C, soft="#EAF8FC"); f.advance(n3, 22)
    n4 = f.node("proc", "SA-optimized population", ["hasil terbaik SA menggantikan agen", "= populasi awal GA"], n=4, accent=SA_C, soft="#EAF8FC"); lane_y1 = n4["y"] + n4["h"] + 14
    f.lane(60, lane_y0, 410, lane_y1, "Tahap 1 · SA", SA_C)
    f.y = lane_y1 + 30
    n5 = f.node("proc", "Evaluate fitness", ["KNN (CV dalam 5×)"], n=5); f.advance(n5, 28)
    n6 = f.node("dec", "Stop?", ["gen maks · stagnasi 10", "· fitness 0"], n=6, w=270, h=114); f.advance(n6, 30)
    n7 = f.node("proc", "Elitism", ["2 kromosom terbaik disalin utuh"], n=7); f.advance(n7, 22)
    n8 = f.node("proc", "GA reproduction", ["tournament → uniform crossover", "→ bit-flip mutation"], n=8); f.advance(n8, 22)
    n9 = f.node("proc", "New generation", ["elite + anak = N individu"], n=9); f.advance(n9, 0)
    ox = 548
    n10 = f.node("proc", "Best mask", ["= subset fitur", "terpilih"], n=10, w=150, cx=ox, y=n6["cy"] - 36)
    e = f.node("term", "End", cx=ox, y=n10["y"] + n10["h"] + 26)
    f.down(s, n1); f.down(n1, n2); f.arrow([n2["bot"], (n2["cx"], n3["y"])]); f.down(n3, n4)
    f.arrow([n4["bot"], (n5["cx"], n5["y"])]); f.down(n5, n6)
    f.down(n6, n7, "Tidak"); f.down(n7, n8); f.down(n8, n9)
    f.arrow([n6["right"], n10["left"]], "Ya", lx=(n6["right"][0] + n10["left"][0]) / 2, ly=n6["cy"] - 14)
    f.arrow([n10["bot"], (e["cx"], e["y"])])
    f.arrow([n9["left"], (28, n9["cy"]), (28, n5["cy"]), n5["left"]], "ulang", lx=28, ly=(n9["cy"] + n5["cy"]) / 2)
    return f.svg(n9["y"] + n9["h"] + 10)


def _svg_pipeline() -> str:
    W, H = 1000, 180
    items = [("Load data", "3 dataset", "#030712"), ("Split", "CV luar 5 × CV dalam 5", "#030712"),
             ("Standardize", "fit di data latih", "#030712"), ("MICC filter", "opsional, filter fitur", "#12A3A7"),
             ("Search", "GA · SA · Hybrid", "#1F6F85"), ("Test", "skor tiap lipatan luar", "#030712")]
    bw, gap, x0, y0, bh = 136, 35.2, 4, 16, 76
    o = ['<defs><filter id="shp" x="-10%" y="-10%" width="120%" height="135%"><feDropShadow dx="0" dy="3" stdDeviation="3.5" flood-color="#171717" flood-opacity=".13"/></filter><marker id="arp" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#9CA3AF"/></marker></defs>']
    for i, (t, sub, c) in enumerate(items):
        x = x0 + i * (bw + gap)
        dash = ' stroke-dasharray="6 4"' if i == 3 else ""
        o.append(f'<rect x="{x}" y="{y0}" width="{bw}" height="{bh}" rx="16" fill="#fff" stroke="{c if i == 3 else "#E5E7EB"}" stroke-width="1.4"{dash} filter="url(#shp)"/>')
        o.append(f'<rect x="{x}" y="{y0}" width="{bw}" height="{bh}" rx="16" fill="{c}" fill-opacity=".07"/>')
        o.append(f'<circle cx="{x + 22}" cy="{y0 + 30}" r="12" fill="{c}"/><text x="{x + 22}" y="{y0 + 34.2}" text-anchor="middle" font-size="12" font-weight="500" fill="#fff">{i + 1}</text>')
        o.append(f'<text x="{x + 41}" y="{y0 + 34}" font-size="14" font-weight="500" fill="#030712">{t}</text>')
        o.append(f'<text x="{x + bw / 2}" y="{y0 + 58}" text-anchor="middle" font-size="11.5" font-weight="500" fill="#4B5563">{sub}</text>')
        if i < len(items) - 1:
            ax = x + bw + 3
            o.append(f'<path class="fcl" d="M{ax},{y0 + bh / 2} L{ax + gap - 9},{y0 + bh / 2}" stroke="#9CA3AF" stroke-width="2.2" stroke-linecap="round" fill="none" marker-end="url(#arp)"/>')
    # batang pembagian data
    by, bhh = 134, 30
    segs = [("Latih", 0.16, "#030712"), ("Latih", 0.16, "#030712"), ("Latih", 0.16, "#030712"), ("Latih", 0.16, "#030712"),
            ("Validasi", 0.16, "#8E6BE0"), ("Uji · skor", 0.20, "#12A3A7")]
    x = 4
    tot = W - 8
    for lbl, fr, c in segs:
        w = tot * fr
        o.append(f'<rect x="{x}" y="{by}" width="{w - 4}" height="{bhh}" rx="13" fill="{c}" filter="url(#shp)"/>'
                 f'<text x="{x + (w - 4) / 2}" y="{by + 20}" text-anchor="middle" font-size="13" font-weight="500" fill="#fff">{lbl}</text>')
        x += w
    o.append(f'<text x="4" y="{by - 8}" font-size="12" font-weight="500" fill="#4B5563">Satu dari 5 lipatan luar (diulang 5×). Di dalam data latih: CV 5 lipatan untuk fitness, lalu lipatan uji dipakai sekali.</text>')
    return f'<div class="fcwrap wide"><svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">{"".join(o)}</svg></div>'


def _svg_wrapper() -> str:
    W, H = 1000, 156
    items = [("Mask 0/1", "kromosom / solusi", "#030712"), ("Pilih kolom", "fitur bernilai 1", "#030712"),
             ("Latih KNN", "di lipatan latih", "#12A3A7"), ("Prediksi", "di lipatan validasi", "#12A3A7"),
             ("Error + rasio", "1 − akurasi · n/d", "#B8860B"), ("Fitness", "0,8·error + 0,2·rasio", "#1F6F85")]
    bw, gap, x0, y0, bh = 136, 35.2, 4, 30, 70
    o = ['<defs><filter id="shw" x="-10%" y="-10%" width="120%" height="135%"><feDropShadow dx="0" dy="3" stdDeviation="3.5" flood-color="#171717" flood-opacity=".13"/></filter><marker id="arw" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#9CA3AF"/></marker></defs>']
    for i, (t, sub, c) in enumerate(items):
        x = x0 + i * (bw + gap)
        o.append(f'<rect x="{x}" y="{y0}" width="{bw}" height="{bh}" rx="16" fill="#fff" stroke="#E5E7EB" stroke-width="1.3" filter="url(#shw)"/>')
        o.append(f'<rect x="{x}" y="{y0}" width="{bw}" height="{bh}" rx="16" fill="{c}" fill-opacity=".08"/>')
        o.append(f'<circle cx="{x + bw / 2}" cy="{y0}" r="11" fill="{c}" stroke="#fff" stroke-width="2.4"/><text x="{x + bw / 2}" y="{y0 + 4}" text-anchor="middle" font-size="11.5" font-weight="500" fill="#fff">{i + 1}</text>')
        o.append(f'<text x="{x + bw / 2}" y="{y0 + 36}" text-anchor="middle" font-size="14.5" font-weight="500" fill="#030712">{t}</text>')
        o.append(f'<text x="{x + bw / 2}" y="{y0 + 56}" text-anchor="middle" font-size="11.8" font-weight="500" fill="#4B5563">{sub}</text>')
        if i < len(items) - 1:
            ax = x + bw + 3
            o.append(f'<path class="fcl" d="M{ax},{y0 + bh / 2} L{ax + gap - 9},{y0 + bh / 2}" stroke="#9CA3AF" stroke-width="2.2" stroke-linecap="round" fill="none" marker-end="url(#arw)"/>')
    last = x0 + 5 * (bw + gap) + bw / 2
    o.append(f'<path class="fcl" d="M{last},{y0 + bh + 4} L{last},{y0 + bh + 30} L{x0 + bw / 2},{y0 + bh + 30} L{x0 + bw / 2},{y0 + bh + 5}" stroke="#9CA3AF" stroke-width="2.2" stroke-linecap="round" fill="none" marker-end="url(#arw)"/>')
    o.append(f'<rect x="{(last + x0 + bw / 2) / 2 - 195}" y="{y0 + bh + 20}" width="390" height="21" rx="10.5" fill="#fff" stroke="#D1D5DB"/>'
             f'<text x="{(last + x0 + bw / 2) / 2}" y="{y0 + bh + 35}" text-anchor="middle" font-size="11.5" font-weight="500" fill="#4B5563">fitness dipakai metaheuristic untuk membandingkan mask</text>')
    return f'<div class="fcwrap wide"><svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">{"".join(o)}</svg></div>'


def _steps_html(color: str, steps: list) -> str:
    out = []
    for i, (t, body) in enumerate(steps):
        out.append(f'<div class="mstep"><span class="mn" style="background:{color}">{t[0]}</span><div><b>{t[1]}</b><p>{body}</p></div></div>')
    return '<div class="msteps">' + "".join(out) + '</div>'


def _tested(a: str, c: str) -> str:
    try:
        vals = _sort_opts(c, sorted(PARAMS[PARAMS["algorithm"] == a][c].unique().tolist()))
        return " / ".join(param_text(c, v) for v in vals)
    except Exception:
        return "—"


def _cmp_table(rows: list) -> str:
    body = "".join(f'<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td></tr>' for a, b, c in rows)
    return ('<div class="card"><div class="card-h"><h3>Reference vs This Study</h3></div><div style="overflow-x:auto"><table class="ftbl">'
            '<thead><tr><th style="width:17%">Aspek</th><th style="width:38%">Referensi</th><th>Penelitian ini</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div></div>')


def _algo_tab(algo: str, title: str, ref: str, diagram: str, steps: list, rows: list, note: str):
    color = _FC_ACC[algo][0]
    html(f'<div class="refline"><span class="dotc" style="background:{color}"></span><b>{title}</b><span>{ref}</span></div>')
    c1, c2 = st.columns([1.3, 1], gap="medium")
    with c1:
        html(f'<div class="card fcard"><div class="card-h"><h3>Flowchart</h3></div>{diagram}</div>')
    with c2:
        html(f'<div class="card"><div class="card-h"><h3>Step by Step</h3></div>{_steps_html(color, steps)}</div>')
    ga_stop = (f"Berhenti bila <b>salah satu</b> terpenuhi: (1) generasi maksimum tercapai ({_tested('GA', 'p_gens')} generasi), "
               "(2) fitness terbaik tidak membaik selama 10 generasi berturut-turut, atau (3) fitness terbaik mencapai 0.")
    sa_stop = (f"Berhenti bila <b>salah satu</b> terpenuhi: (1) suhu turun sampai T ≤ Tf = 0,01 (dicek di awal tiap iterasi), "
               f"atau (2) langkah maksimum habis ({_tested('SA', 'p_iters')} langkah). Dengan pendinginan T ← T × cooling, "
               "cooling kecil membuat suhu cepat habis sehingga SA berhenti sebelum langkah maksimum.")
    hy_stop = (f"Ada dua tahap. Tahap 1: SA pada tiap agen berhenti bila T ≤ 0,01 atau {_tested('Hybrid_GA_SA', 'p_iters')} langkah habis. "
               f"Tahap 2: GA berhenti bila generasi maksimum tercapai ({_tested('Hybrid_GA_SA', 'p_gens')} generasi), "
               "fitness tidak membaik selama 10 generasi, atau fitness mencapai 0.")
    callout("info", "Kriteria berhenti", {"GA": ga_stop, "SA": sa_stop}.get(algo, hy_stop))


_MT_CSS = """<style>
[data-testid="stMain"]:has(.mtk) .page-h{padding:1rem 1.5rem!important;margin:0 0 .7rem!important}
[data-testid="stMain"]:has(.mtk) .page-h .eyebrow{font-size:.78rem!important;padding:.3rem .7rem!important;margin-bottom:.4rem!important}
[data-testid="stMain"]:has(.mtk) .page-h h1{font-size:1.9rem!important;margin:0 0 .3rem!important;line-height:1.1!important}
[data-testid="stMain"]:has(.mtk) .page-h .lead{font-size:.88rem!important;line-height:1.45!important}
[data-testid="stMain"]:has(.mtk) .card{padding:.9rem 1.1rem!important;margin-bottom:.6rem!important}
[data-testid="stMain"]:has(.mtk) .card-h{margin-bottom:.4rem!important}
[data-testid="stMain"]:has(.mtk) .card-h h3{font-size:1.02rem!important}
[data-testid="stMain"]:has(.mtk) .card-h>span{font-size:.78rem!important}
[data-testid="stMain"]:has(.mtk) .card p,[data-testid="stMain"]:has(.mtk) .card li,[data-testid="stMain"]:has(.mtk) .small{font-size:.84rem!important;line-height:1.5!important}
[data-testid="stMain"]:has(.mtk) .plist{line-height:1.5!important}
[data-testid="stMain"]:has(.mtk) .plist li{font-size:.84rem!important;margin-bottom:.2rem!important}
[data-testid="stMain"]:has(.mtk) .refline{margin:0 0 .5rem!important;font-size:.82rem!important}
[data-testid="stMain"]:has(.mtk) .refline b{font-size:.95rem!important}
[data-testid="stMain"]:has(.mtk) .mstep{padding:.35rem .2rem!important;gap:.6rem!important}
[data-testid="stMain"]:has(.mtk) .mstep .mn{flex-basis:1.4rem!important;height:1.4rem!important;font-size:.74rem!important}
[data-testid="stMain"]:has(.mtk) .mstep b{font-size:.9rem!important}
[data-testid="stMain"]:has(.mtk) .mstep p{font-size:.8rem!important;line-height:1.42!important;margin:.05rem 0 0!important}
[data-testid="stMain"]:has(.mtk) .callout{padding:.6rem .9rem!important;margin:.3rem 0 .6rem!important}
[data-testid="stMain"]:has(.mtk) .callout span.tx{font-size:.82rem!important;line-height:1.5!important}
[data-testid="stMain"]:has(.mtk) .callout>div:last-child>b:first-child{font-size:.9rem!important}
[data-testid="stMain"]:has(.mtk) .ftbl th{padding:.4rem .6rem!important;font-size:.76rem!important}
[data-testid="stMain"]:has(.mtk) .ftbl td{padding:.4rem .6rem!important;font-size:.8rem!important;line-height:1.35!important}
[data-testid="stMain"]:has(.mtk) .fcell{padding:.6rem .8rem!important}.fcell b{font-size:.84rem!important}
[data-testid="stMain"]:has(.mtk) .fcell p{font-size:.8rem!important;line-height:1.4!important}
[data-testid="stMain"]:has(.mtk) .fml{font-size:.8rem!important;white-space:normal!important;overflow-wrap:anywhere}
[data-testid="stMain"]:has(.mtk) .fgrid{gap:.6rem!important}
[data-testid="stMain"]:has(.mtk) .sec-h{margin:.8rem 0 .4rem!important}
[data-testid="stMain"]:has(.mtk) .sec-h h2{font-size:1.15rem!important}
[data-testid="stMain"]:has(.mtk) .sec-h p{font-size:.85rem!important}
</style><div class="mtk" style="display:none"></div>"""


def page_method():
    html(_MT_CSS)
    page_header("Methodology",
                "Rancangan eksperimen dan cara kerja tiga metode seleksi fitur. Setiap metode punya diagram alir yang disusun dari jurnal referensi, lalu disesuaikan dengan implementasi penelitian ini.")
    t0, t1, t2, t3, t4, t5 = st.tabs(["Overview", "Genetic Algorithm", "Simulated Annealing", "Hybrid GA–SA", "Parameters", "Formulas"])

    with t0:
        n_cfg = {a: PARAMS[PARAMS["algorithm"] == a]["config_id"].nunique() if "algorithm" in PARAMS.columns else "-" for a in ALG_KEYS}
        html(f'<div class="card"><div class="card-h"><h3>Experiment Pipeline</h3><span>{N_RUNS:,} run · 5 seed × 5 lipatan</span></div>{_svg_pipeline()}</div>')
        html(f'<div class="card"><div class="card-h"><h3>How a Subset Gets Its Score</h3><span>wrapper evaluation</span></div>{_svg_wrapper()}'
             '<p class="small" style="margin-top:.2rem">Setiap metode hanya perlu satu hal: skor untuk sebuah subset fitur. Skor itu selalu dihitung dengan cara yang sama, sehingga perbandingan antar metode adil.</p></div>')
        a, b = st.columns(2, gap="medium")
        with a:
            html('<div class="card" style="height:100%"><div class="card-h"><h3>Evaluation Protocol</h3></div><ul class="plist">'
                 '<li><b>Nested CV 5 × 5.</b> Fitness dari validasi silang 5 lipatan di dalam data latih. Skor akhir dari lipatan uji luar yang tidak pernah dipakai saat mencari fitur, dirata-ratakan lintas 5 lipatan.</li>'
                 '<li><b>5 seed</b> per kombinasi (42 dan empat lainnya), supaya hasil tidak bergantung keberuntungan satu run.</li>'
                 '<li><b>Pemilihan terbaik</b> berdasarkan fitness validasi terendah, bukan skor test.</li>'
                 '<li><b>Nilai k KNN</b> dikalibrasi dengan CV dalam (halaman KNN, bagian C), lalu beberapa nilai k diuji.</li>'
                 '<li><b>Metrik uji:</b> akurasi, F1-macro, dan ROC-AUC (dari proporsi tetangga per kelas), dilaporkan sebagai rata-rata ± simpangan baku antar lipatan.</li></ul></div>')
        with b:
            html('<div class="card" style="height:100%"><div class="card-h"><h3>Two Scenarios, One Baseline</h3></div><ul class="plist">'
                 '<li><b>All features (Direct):</b> metode mencari di seluruh fitur, populasi awal acak.</li>'
                 '<li><b>MICC + Clustering:</b> fitur disaring dulu dengan MICC, populasi awal dari perwakilan cluster.</li>'
                 '<li><b>Baseline:</b> KNN dengan semua fitur.</li>'
                 f'<li><b>Kombinasi parameter:</b> GA {n_cfg["GA"]}, SA {n_cfg["SA"]}, Hybrid {n_cfg["Hybrid_GA_SA"]}.</li></ul></div>')

    ga_steps = [
        ((1, "Initialize Population"), "N kromosom, tiap kromosom d bit (1 = fitur dipakai). Di skenario Direct bit diisi acak. Di MICC + Clustering populasi awal berasal dari perwakilan cluster supaya tersebar lebih merata."),
        ((2, "Evaluate Fitness"), "Fitur bernilai 1 dipilih, KNN dilatih di lipatan latih dalam lalu menebak lipatan validasinya (CV 5 lipatan, errornya dirata-ratakan). Fitness = 0,8 × error + 0,2 × rasio fitur. Makin kecil makin baik."),
        ((3, "Stopping Check"), "Berhenti bila generasi maksimum tercapai, fitness terbaik tidak membaik selama 10 generasi, atau fitness mencapai 0. Kalau tidak, evolusi berlanjut."),
        ((4, "Elitism"), "Dua kromosom terbaik disalin utuh ke generasi berikutnya (EliteCount = 2) sehingga solusi terbaik tidak hilang."),
        ((5, "Tournament Selection"), "Tiga kromosom acak diadu, fitness terkecil menang. Dilakukan dua kali untuk mendapat dua induk."),
        ((6, "Uniform Crossover"), "Dengan peluang pc, setiap posisi gen kedua induk ditukar dengan peluang 0,5 sehingga lahir dua anak. Bila tidak ada crossover, anak berupa salinan induk."),
        ((7, "Bit-Flip Mutation"), "Tiap bit anak dibalik dengan peluang pm. Mode Adaptif menggeser pc ke 0,60 dan menurunkan pm hingga 20% nilai awal secara linear. Mask kosong diperbaiki dengan satu bit acak."),
        ((8, "New Generation"), "Elite dan anak mengisi populasi baru sebesar N, lalu kembali ke langkah 2."),
        ((9, "Final Subset"), "Mask terbaik sepanjang run menjadi subset fitur akhir, lalu dievaluasi satu kali di test set."),
    ]
    ga_rows = [
        ("Populasi awal", "Matriks biner acak N × d (N = 100)", f"Acak (Direct) atau perwakilan cluster (MICC + Clustering). N = {_tested('GA', 'p_pop')}"),
        ("Fitness", "Error klasifikasi kNN (k = 3), dikalikan penalti jumlah fitur", "0,8 × error + 0,2 × rasio fitur, k dari kalibrasi validation"),
        ("Seleksi", "Tournament ukuran 2", "Tournament ukuran 3, dua kali per pasangan induk"),
        ("Elitism", "EliteCount = 2", "Sama: 2 individu terbaik"),
        ("Crossover", "Aritmetika (XOR), fraksi 0,8", f"Uniform crossover, pc = {_tested('GA', 'p_pc')}"),
        ("Mutasi", "Uniform, pm = 0,1", f"Bit-flip, pm = {_tested('GA', 'p_pm')}; mode Tetap atau Adaptif"),
        ("Berhenti", "Maks. 300 generasi, atau stagnasi 100 generasi", f"Maks. {_tested('GA', 'p_gens')} generasi, stagnasi 10 generasi, atau fitness 0"),
    ]
    with t1:
        _algo_tab("GA", "Genetic Algorithm", "Oluleye dkk. (2014), A Genetic Algorithm-Based Feature Selection · Fig. 2",
                  _diagram_ga(), ga_steps, ga_rows,
                  "Kerangka alir mengikuti referensi (populasi awal, evaluasi KNN, seleksi, elite/crossover/mutasi, populasi baru, cek berhenti). "
                  "Operator dan nilai parameternya disesuaikan agar sama dengan yang dipakai di notebook, termasuk fitness yang menambahkan rasio fitur.")

    sa_steps = [
        ((1, "Initial Solution"), "Satu mask: acak (Direct) atau perwakilan cluster (MICC + Clustering)."),
        ((2, "Set Temperature"), "Suhu mulai dari T0. Solusi awal dievaluasi dan dicatat sebagai best-so-far."),
        ((3, "Continue?"), "Ulangi selama suhu masih di atas Tf (0,01) dan jumlah langkah belum habis."),
        ((4, "Generate Neighbor"), "Balik tepat satu bit acak, artinya menambah atau membuang satu fitur."),
        ((5, "Evaluate Neighbor"), "Fitness neighbor dihitung dengan KNN yang sama seperti GA."),
        ((6, "Compute Δ and P"), "Δ = fitness neighbor − fitness saat ini. Δ dikali 10⁴ agar sebanding dengan T0 100 sampai 500. P = 1 bila Δ ≤ 0, selain itu P = exp(−Δ·10⁴ / T)."),
        ((7, "Accept or Reject"), "Terima bila Δ ≤ 0 atau angka acak r < P. Saat suhu tinggi solusi yang lebih buruk sering diterima (eksplorasi), saat dingin hampir selalu ditolak (eksploitasi)."),
        ((8, "Update Best"), "Best-so-far hanya berganti bila solusi saat ini lebih baik."),
        ((9, "Cool Down"), "T ← T × cooling (pendinginan geometrik), lalu kembali ke langkah 3."),
        ((10, "Final Subset"), "Best-so-far menjadi subset fitur akhir dan dievaluasi di test set."),
    ]
    sa_rows = [
        ("Solusi awal", "Kandidat acak", "Acak (Direct) atau perwakilan cluster (MICC + Clustering)"),
        ("Suhu", "T0 = 100, cooling c = 0,93", f"T0 = {_tested('SA', 'p_T0')}, cooling = {_tested('SA', 'p_cooling')}"),
        ("Neighbor", "Solusi baru di sekitar solusi saat ini", "Balik tepat 1 bit"),
        ("Penerimaan", "Terima bila exp(−δ/T) memenuhi pembanding r", "Metropolis: Δ ≤ 0 selalu, selain itu bila r < exp(−10⁴·Δ / T)"),
        ("Fitness", "Error KNN (k = 5)", "0,8 × error + 0,2 × rasio fitur"),
        ("Berhenti", "Suhu mencapai Tf (maks. 200 iterasi)", f"T ≤ Tf = 0,01 atau langkah habis ({_tested('SA', 'p_iters')} langkah)"),
    ]
    with t2:
        _algo_tab("SA", "Simulated Annealing", "Priyadarshini dkk. (2023), Physics-Inspired Metaheuristic Algorithms in Feature Selection with KNN · bagian 2.3.1",
                  _diagram_sa(), sa_steps, sa_rows,
                  "Referensi menjelaskan SA secara umum (T = T × c dan peluang menerima solusi lebih buruk). Di penelitian ini neighbor dibuat dengan membalik satu bit, "
                  "dan selisih fitness diskalakan 10⁴ karena selisih aslinya sangat kecil dibanding suhu awal.")

    hy_steps = [
        ((1, "MICC Filter"), "Hanya di skenario MICC + Clustering. Skor = 0,9 × MI − 0,1 × rata-rata |PCC|, lalu hanya top-d fitur yang diteruskan (WDBC 20, SPECTF 30, Leukemia 500). Dihitung dari data latih lipatan luar saja."),
        ((2, "Clustering Initialization"), "Dibuat 4N mask acak dan N pusat cluster acak. Tiap kandidat masuk cluster dengan similarity tertinggi (0,7 / jarak Hamming + 0,3 / selisih akurasi). Wakil cluster = anggota terbaik yang fitness-nya di bawah rata-rata cluster. Skenario Direct memakai populasi acak."),
        ((3, "SA on Every Agent"), "Tahap 1. Setiap agen populasi awal menjadi solusi awal SA: balik 1 bit, terima dengan aturan Metropolis, suhu didinginkan geometrik, sebanyak sa_iters langkah. Ini sama dengan alur tab Simulated Annealing, dijalankan sekali per agen."),
        ((4, "SA-Optimized Population"), "Solusi terbaik SA menggantikan agen asalnya (best-so-far tidak pernah lebih buruk dari awal). Kumpulan hasilnya menjadi populasi awal GA."),
        ((5, "Evaluate Fitness"), "Tahap 2 (GA) dimulai. Seluruh populasi dievaluasi dengan KNN (CV dalam 5 lipatan)."),
        ((6, "Stopping Check"), "Berhenti bila generasi maksimum tercapai, tidak ada perbaikan selama 10 generasi, atau fitness 0."),
        ((7, "Elitism"), "Dua individu terbaik langsung dibawa ke generasi berikutnya."),
        ((8, "GA Reproduction"), "Tournament (3 peserta), uniform crossover, lalu bit-flip mutation, persis seperti tab Genetic Algorithm. pc dan pm bisa Tetap atau Adaptif."),
        ((9, "New Generation"), "Elite dan anak membentuk populasi baru, lalu kembali ke langkah 5."),
        ((10, "Final Subset"), "Mask terbaik sepanjang run menjadi subset fitur akhir dan dievaluasi di test set."),
    ]
    hy_rows = [
        ("Urutan", "MICC → cluster init → SA pada semua agen → GA", "Sama: MICC → cluster init → SA pada semua agen → GA"),
        ("Peran SA", "Mengoptimasi populasi awal sekali di depan", "Sama: SA pada setiap agen, hasilnya menjadi populasi awal GA"),
        ("Fitness", "β·akurasi + (1−β)[γ(1 − n/d) + (1−γ)·MI rata-rata]", "0,8 × error + 0,2 × rasio fitur (diminimalkan)"),
        ("Seleksi GA", "Roulette wheel", "Tournament ukuran 3 dan elitism 2"),
        ("Crossover / mutasi", "Uniform crossover; Pc dan Pm adaptif berdasarkan fitness rata-rata", f"Uniform crossover; pc = {_tested('Hybrid_GA_SA', 'p_pc')}, pm = {_tested('Hybrid_GA_SA', 'p_pm')}; Tetap atau Adaptif linear"),
        ("SA", "Pacceptance berbasis iterasi, MaxIter", f"Metropolis, T0 = {_tested('Hybrid_GA_SA', 'p_T0')}, cooling = {_tested('Hybrid_GA_SA', 'p_cooling')}, {_tested('Hybrid_GA_SA', 'p_iters')} langkah per agen"),
        ("Filter fitur", "MICC, lalu clustering", "Sama (skenario MICC + Clustering); skenario Direct tanpa filter"),
    ]
    with t3:
        _algo_tab("Hybrid_GA_SA", "Hybrid GA–SA", "Marjit dkk. (2023), SA aided GA for gene selection from microarray data · Fig. 1, Algorithm 1 dan 2",
                  _diagram_hy(), hy_steps, hy_rows,
                  "Alur mengikuti referensi (SAGA): SA lebih dulu pada seluruh agen, lalu GA dari populasi hasil SA. Yang disesuaikan hanya operator GA "
                  "(tournament dan elitism), fungsi fitness (error + rasio fitur), dan aturan SA (neighbor 1 bit, Δ diskalakan 10⁴) agar konsisten dengan GA dan SA di penelitian ini.")

    with t4:
        rows = []
        for a in ALG_KEYS:
            for c in PARAM_ORDER[a]:
                vals = sorted(PARAMS[PARAMS["algorithm"] == a][c].unique().tolist()) if "algorithm" in PARAMS.columns else []
                vals = _sort_opts(c, vals)
                rows.append(f'<tr><td><b>{ALG_SHORT[a]}</b></td><td>{PARAM_INFO[c][0]}</td><td>{", ".join(param_text(c, v) for v in vals)}</td><td style="color:{BODY}">{PARAM_INFO[c][1]}</td></tr>')
        html('<div class="card"><div class="card-h"><h3>Tested Values</h3></div><div style="overflow-x:auto"><table class="ftbl"><thead><tr><th>Metode</th><th>Parameter</th><th>Nilai</th><th>Arti</th></tr></thead>'
             f'<tbody>{"".join(rows)}</tbody></table></div>'
             + ('<p class="small" style="margin-top:.6rem">GA dan Hybrid memakai grid parameter GA yang sama persis (32 konfigurasi), jadi keduanya punya peluang pencarian parameter yang setara. Tahap SA pada Hybrid memakai satu setelan tetap, sehingga selisih GA vs Hybrid berasal dari tahap SA itu. SA diuji dengan grid penuhnya sendiri (12 konfigurasi).</p></div>' if HYBRID_V6 else
                '<p class="small" style="margin-top:.6rem">GA dan SA diuji dengan grid penuh. Hybrid memakai desain sebagian (fractional) karena kombinasi penuhnya terlalu banyak, itulah sebabnya pilihan parameter Hybrid lebih sedikit.</p></div>'))

    with t5:
        _frac = lambda n, d: f'<span class="fr"><span>{n}</span><span>{d}</span></span>'
        forms = [
            ("Fitness", f"fitness = {ALPHA} × error_KNN + {BETA} × (fitur_terpilih / fitur_total)", "Makin kecil makin baik. Mask kosong diperbaiki dengan satu bit acak."),
            ("Mutual Information (MI)", "MI(X, Y) = ψ(N) + ⟨ψ(k<sub>i</sub>)⟩ − ⟨ψ(N<sub>y<sub>i</sub></sub>)⟩ − ⟨ψ(m<sub>i</sub>)⟩", "Estimasi MI menggunakan K-Nearest Neighbor (k=3). ψ adalah fungsi digamma."),
            ("Korelasi Pearson (PCC)", "r<sub>ij</sub> = " + _frac("Σ<sub>k=1</sub><sup>n</sup> (x<sub>ki</sub> − x̄<sub>i</sub>)(x<sub>kj</sub> − x̄<sub>j</sub>)", "√( Σ<sub>k=1</sub><sup>n</sup> (x<sub>ki</sub> − x̄<sub>i</sub>)² · Σ<sub>k=1</sub><sup>n</sup> (x<sub>kj</sub> − x̄<sub>j</sub>)² )"), "Nilainya antara −1 dan 1. Nilai absolut yang dekat 1 berarti dua fitur sangat berkaitan secara linear."),
            ("Skor MICC", "MICC<sub>j</sub> = 0.90 · MI<sub>j</sub> − 0.10 · " + _frac("Σ<sub>i≠j</sub> |r<sub>ij</sub>|", "d − 1"), "MI<sub>j</sub> adalah relevansi fitur ke-j terhadap kelas. Suku kedua adalah rata-rata |PCC| fitur ke-j terhadap fitur lain (penalti redundansi), dengan d jumlah fitur. Dihitung dari data latih lipatan luar saja."),
            ("Similarity cluster", "S = 0,7 / (Hamming + ε) + 0,3 / (|Δ akurasi| + ε)", "Dipakai menempatkan kandidat ke cluster terdekat."),
            ("Penerimaan SA", "P = 1 jika Δ ≤ 0, selain itu P = exp(−10⁴·Δ / T)", "Δ = fitness neighbor − fitness saat ini."),
            ("Pendinginan", "T ← T × cooling, berhenti bila T ≤ 0,01", "Pendinginan geometrik."),
            ("GA adaptif", "pc: nilai awal → 0,60 · pm: nilai awal → 20% nilai awal", "Jadwal linear terhadap progres generasi."),
        ]
        cards = "".join(f'<div class="fcell"><b>{t}</b><div class="fml">{f}</div><p>{n}</p></div>' for t, f, n in forms)
        html(f'<div class="card"><div class="card-h"><h3>Formulas</h3></div><div class="fgrid">{cards}</div></div>')



# ═════════════════════════════════════════════════════════════════════════════
# Halaman: BANDINGKAN SENDIRI
# ═════════════════════════════════════════════════════════════════════════════
def page_compare():
    page_header("Compare Your Own Way",
                "Penasaran GA vs SA pada dataset tertentu, atau dua parameter GA yang berbeda? Susun sendiri perbandingannya di sini. "
                "Setiap menu hanya menampilkan pilihan yang benar-benar ada hasilnya.")
    t1, t2 = st.tabs(["Custom Compare", "Dataset Scaling"])
    with t1:
        render_custom_compare()
    with t2:
        render_dataset_scaling()


# ═════════════════════════════════════════════════════════════════════════════
# Router
# ═════════════════════════════════════════════════════════════════════════════
{"home": page_home, "data": page_data, "knn": page_knn, "meta": page_meta,
 "results": page_results, "compare": page_compare, "conclusion": page_conclusion, "method": page_method}[page]()
render_next_step()
render_footer()

