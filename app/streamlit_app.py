"""Streamlit demo for the ECG beat classifier.

The parsing rules here mirror mobile/lib/data/signal_parser.dart (comments, a
(time, ecg) two-column layout) and the Android input options (unit, polarity).
"""

import json
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.signal_io import (  # noqa: E402
    HIGH_AMPLITUDE,
    LOW_AMPLITUDE,
    UNIT_FACTORS,
    UNIT_MICROVOLTS,
    UNIT_MV,
    UNIT_VOLTS,
    apply_unit,
    decode_uploaded,
    describe_columns,
    heart_rate_bpm,
    read_signal_frame,
)
from src.explain import explain  # noqa: E402
from src.features_v3 import FEATURE_NAMES  # noqa: E402
from src.pipeline import CLASSES, analyze_portable, load_model  # noqa: E402
from src.portable import SignalError  # noqa: E402

SAMPLES_DIR = os.path.join(ROOT, "app", "samples")
MODEL_PATH = os.path.join(ROOT, "export", "ecg_model_v3.json")

COLORS = {"N": "#2E9E5B", "S": "#F0A020", "V": "#D63A3A"}
NAMES = {"N": "Normal", "S": "Supraventricular", "V": "Ventricular"}

st.set_page_config(page_title="ECG Arrhythmia Classifier", page_icon="🫀", layout="wide")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


def run_analysis(sig, fs):
    return analyze_portable(sig, fs, get_model())


def _set_unit(unit):
    st.session_state["sig_unit"] = unit


def _stretch_width_kwargs(version=None):
    """Return full-width kwargs compatible with Streamlit <1.49 and >=1.49."""
    raw = st.__version__ if version is None else version
    match = re.match(r"^\s*(\d+)(?:\.(\d+))?", str(raw))
    parsed = (int(match.group(1)), int(match.group(2) or 0)) if match else (0, 0)
    if parsed >= (1, 49):
        return {"width": "stretch"}
    return {"use_container_width": True}


st.title("BioVanta ECG")
st.caption(
    "Research explorer for N (including mapped non-ectopic beats), supraventricular ectopic (S) "
    "or ventricular ectopic (V). "
    "Research and non-clinical software — not a certified medical device and "
    "not intended for clinical diagnosis or treatment decisions."
)

# ---------- input ----------
source = st.sidebar.radio("Signal source", ["Sample record", "Upload CSV"])

if "sig_unit" not in st.session_state:
    st.session_state["sig_unit"] = UNIT_MV

raw_values = None
column_note = None

if source == "Sample record":
    samples = sorted(f for f in os.listdir(SAMPLES_DIR) if f.endswith(".csv"))
    name = st.sidebar.selectbox("Sample", samples)
    with open(os.path.join(SAMPLES_DIR, name), encoding="utf-8-sig") as handle:
        text = handle.read()
    invert = False
    fs = 360
    try:
        frame = read_signal_frame(text)
        candidates, time_column = describe_columns(frame)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    signal_column = st.sidebar.selectbox("ECG column", candidates)
    raw_values = frame[signal_column].to_numpy(dtype=float)
else:
    fs = int(
        st.sidebar.number_input("Sampling rate (Hz)", min_value=10, max_value=2000, value=360, step=1)
    )
    st.sidebar.selectbox("Input unit", list(UNIT_FACTORS), key="sig_unit")
    invert = st.sidebar.checkbox("Invert polarity", value=False)
    st.sidebar.warning(
        "Hosted analysis sends uploads to the server. Use anonymized research signals or run locally."
    )
    up = st.sidebar.file_uploader(
        "CSV with one column of ECG samples, or (time, ecg)", type=["csv", "txt"]
    )
    if up is None:
        st.info("Upload a CSV file to start.")
        st.stop()

    if up.size > 20 * 1024**2:
        st.error("File exceeds 20 MiB. Split it before upload.")
        st.stop()
    try:
        frame = read_signal_frame(decode_uploaded(up.getvalue()))
        candidates, time_column = describe_columns(frame)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    signal_column = st.sidebar.selectbox("ECG column", candidates)
    if time_column is not None:
        column_note = "Using the ECG column %s (time column %s ignored)." % (signal_column, time_column)
    else:
        column_note = "Using the ECG column %s." % signal_column
    raw_values = frame[signal_column].to_numpy(dtype=float)

if column_note:
    st.caption(column_note)

if source == "Sample record":
    sig = apply_unit(raw_values, UNIT_MV, False)
    unit = UNIT_MV
else:
    unit = st.session_state["sig_unit"]
    sig = apply_unit(raw_values, unit, invert)

if not np.isfinite(sig).any():
    st.error("That file contains no finite numbers.")
    st.stop()

if len(sig) < 10 * fs:
    st.error("The signal is too short. Please provide at least 10 seconds of ECG.")
    st.stop()

# ---------- analysis ----------
try:
    with st.spinner("Analyzing..."):
        res = run_analysis(sig, fs)
except SignalError as exc:
    st.error(str(exc))
    st.stop()

peaks, pred, proba, scores = res["peaks"], res["pred"], res["proba"], res["scores"]
sig_f, fs_ = res["signal"], res["fs"]

q = res["quality"]
if q["category"] == "unusable":
    st.error("Unusable signal. Inspect missing samples, flat segments and input range.")
    st.stop()
if q["category"] == "poor":
    st.warning(
        "Possible acquisition artifacts. Review recording quality before interpreting any model output."
    )
st.caption(
    f"Quality heuristic · {q['category']} · {q['score']}/100   |   {len(res['detected_peaks'])} peaks   |   {fs} Hz input   |   HGB 3.1 · DSP 3.2"
)

# Robust amplitude after the 0.5-40 Hz band-pass: a hint about the input unit,
# never an automatic conversion.
amplitude = float(np.percentile(sig_f, 99) - np.percentile(sig_f, 1)) if len(sig_f) else 0.0
if amplitude < LOW_AMPLITUDE and unit != UNIT_VOLTS:
    st.warning(
        "The filtered signal spans only %.3f units. Model classification is now "
        "scale-invariant, so beat predictions remain unchanged, but the file may "
        "be in volts rather than millivolts (a normal ECG spans about 1 mV); "
        "selecting the right unit ensures an accurate mV vertical axis on the plot." % amplitude
    )
    st.button("Treat the input as volts (x1000)", on_click=_set_unit, args=(UNIT_VOLTS,))
elif amplitude > HIGH_AMPLITUDE and unit != UNIT_MICROVOLTS:
    st.warning(
        "The filtered signal spans %.0f units. Model classification is now "
        "scale-invariant, so beat predictions remain unchanged, but the file may "
        "be in microvolts or raw ADC counts rather than millivolts; selecting the "
        "right unit ensures an accurate mV vertical axis on the plot." % amplitude
    )
    st.button("Treat the input as microvolts (x0.001)", on_click=_set_unit, args=(UNIT_MICROVOLTS,))

if len(peaks) == 0:
    st.warning("No heartbeats could be detected in this signal.")
    st.stop()

labels = np.array(CLASSES)[pred]
duration = len(sig_f) / fs_
bpm = heart_rate_bpm(peaks, fs_)
heart_rate = "—" if bpm is None else "%.0f" % bpm

c1, c2, c3, c4 = st.columns(4)
c1.metric("Beats analyzed", len(peaks))
c2.metric("Heart rate (bpm)", heart_rate)
c3.metric("Supraventricular (S)", int((labels == "S").sum()))
c4.metric("Ventricular (V)", int((labels == "V").sum()))

# ---------- plot ----------
win = st.slider("Window length (seconds)", 3, 15, 8)
win = min(float(win), max(duration, 0.5))
max_start = duration - win
if max_start >= 0.5:
    start = st.slider("Start time (seconds)", 0.0, float(max_start), 0.0, step=0.5)
else:
    start = 0.0

i0 = int(start * fs_)
i1 = min(int((start + win) * fs_), len(sig_f))
t = np.arange(i0, i1) / fs_

fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(t, sig_f[i0:i1], lw=1, color="#333")
in_win = (peaks >= i0) & (peaks < i1)
for c in ["N", "S", "V"]:
    sel = in_win & (labels == c)
    ax.scatter(
        peaks[sel] / fs_,
        sig_f[peaks[sel]],
        s=40,
        color=COLORS[c],
        label="%s - %s" % (c, NAMES[c]),
        zorder=3,
    )
ax.set_xlabel("Time (s)")
ax.set_ylabel("Amplitude (mV)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8, frameon=False)
st.pyplot(fig)
plt.close(fig)

# ---------- summary ----------
left, right = st.columns(2)
with left:
    st.subheader("Beat counts")
    counts = pd.Series(labels).value_counts().reindex(["N", "S", "V"], fill_value=0)
    st.bar_chart(counts)
with right:
    st.subheader("Detected S and V beats")
    st.caption("`score`: relative model score, uncalibrated.")
    beats = pd.DataFrame(
        {
            "time (s)": np.round(peaks / fs_, 2),
            "class": labels,
            "score": np.round(scores[np.arange(len(pred)), pred], 2),
        }
    )
    st.dataframe(beats[beats["class"] != "N"], height=250, **_stretch_width_kwargs())

explorer, rhythm, quality_tab, methods = st.tabs(
    ["Beat explorer", "Rhythm", "Signal quality", "Research models"]
)
with explorer:
    i = int(st.number_input("Beat index", 1, len(pred), 1)) - 1
    c = int(pred[i])
    st.subheader(f"{labels[i]} · {peaks[i] / fs_:.3f} s")
    margin = np.diff(np.sort(scores[i])[-2:])[0]
    st.caption(
        f"Raw estimate {proba[i, c]:.4f} · Weighted score {scores[i, c]:.4f} · Margin {margin:.4f} · Uncalibrated"
    )
    waveform = np.lib.stride_tricks.sliding_window_view(sig_f, 200)[peaks - 90]
    median = np.median(waveform, axis=0)
    st.line_chart(
        pd.DataFrame(
            {"Beat": waveform[i], "Median": median, "Difference": waveform[i] - median},
            index=(np.arange(200) - 90) / 0.36,
        ),
        x_label="From peak (ms)",
        y_label="Filtered mV",
    )
    st.subheader("Why this beat?")
    _, effects = explain(get_model()["model"], res["features"][i], c)
    order = np.argsort(abs(effects))[-8:]
    st.bar_chart(
        pd.Series(effects[order], index=np.array(FEATURE_NAMES)[order], name="Logit effect"),
        horizontal=True,
    )
    st.caption(
        "Signed tree-path effects on the selected raw class logit under equal child weights. Approximate feature attribution only. No causal interpretation."
    )
with rhythm:
    rr = np.diff(peaks) * 1000 / fs_
    if len(rr) > 1:
        st.line_chart(pd.Series(rr, index=peaks[1:] / fs_, name="RR (ms)"))
        st.scatter_chart(
            pd.DataFrame({"RR (ms)": rr[:-1], "Next RR (ms)": rr[1:]}), x="RR (ms)", y="Next RR (ms)"
        )
    else:
        st.info("At least three classified beats are needed for interval pairs.")
with quality_tab:
    st.write(
        "Two-second checks flag flat segments, missing values, possible clipping, slow drift and rapid fluctuations. Inspect lead contact, motion and acquisition settings. A high score cannot rule out noise."
    )
    st.json({k: v for k, v in q.items() if k != "windows"})
    for a, b, flags in q["windows"][:10]:
        st.write(f"{a / fs:.1f}–{b / fs:.1f} s · {', '.join(flags)}")
with methods:
    st.write(
        "Only the frozen 84-feature HGB runs here. The waveform CNN, temporal CNN and RR hybrid are development experiments. Their validation scores cannot be compared directly to DS2."
    )
    st.write(
        "Strict DS2 excludes 202 because 201 appears in training. Matched macro F1 was 0.704 across 21 patients. Counting missed references and extra classified detections yielded 0.693."
    )
report = dict(
    model="HGB 3.1",
    dsp="3.2",
    source_hz=fs,
    unit=unit,
    inverted=invert,
    duration_s=duration,
    quality=q,
    detected=len(res["detected_peaks"]),
    classified=len(pred),
    beats=beats.to_dict("records"),
    scope="Research only. Uncalibrated. No F prediction.",
)
st.download_button(
    "Download research JSON", json.dumps(report, allow_nan=False), "biovanta.json", "application/json"
)
st.download_button("Download beat CSV", beats.to_csv(index=False), "beats.csv", "text/csv")

with st.expander("About this model"):
    st.markdown(
        "- **v3.2 DSP + frozen v3.1.0 HistGradientBoosting** (`max_iter=100`, 65 early-stopped boosting iterations × 3 classes, 84 scale-invariant "
        "local-rhythm, recording-template, and P/QRS/T features + amplitude-drop resilient Pan–Tompkins; compact 163 KB JSON) trained "
        "on the MIT-BIH Arrhythmia Database (22 `DS1` training patients).\n"
        "- **MIT-BIH `DS2` (22 records, 21 unseen people, matched beats):** **N 0.972**, **V 0.952**, "
        "**S 0.202** (across 21 patients excluding record `232`: **0.382**), "
        "**Macro F1 0.708**, **Accuracy 94.8%**.\n"
        "- **External validation on PhysioNet `SVDB` (all 78 records, 128 Hz → 360 Hz, zero retraining, matched beats):** "
        "**Macro F1 0.720**, **S 0.411**, **V 0.793**, **Accuracy 91.5%**.\n"
        "- **Sustained atrial rhythm limitation:** Recordings dominated by continuous ectopic "
        "atrial beats (such as MIT-BIH record `232`, where 77.7% of beats are `S`) shift the "
        "recording-median beat template and local rhythm baseline toward the abnormal rhythm itself, "
        "lowering `S` recall in sustained atrial rhythms.\n"
        "- Fusion (`F`) beats are not predicted: 372 of 414 training `F` beats came from a single "
        "patient (`208`) and predicting `F` caused severe false alarms.\n"
        "- `score` is the normalized decision-weighted model score (relative and uncalibrated, "
        "not a calibrated clinical probability).\n"
        "- Research and non-clinical software — not a certified medical device and not intended "
        "for clinical diagnosis or treatment decisions."
    )
