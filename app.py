"""Streamlit UI for the Signature Forgery Detector.

Run:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.predict import MODELS, Prediction, is_borderline, label_for, models_available, predict
from src.preprocess import ImageError

DEMO_DIR = Path(__file__).parent / "data" / "demo"
STEP_TITLES = {
    "original": "1. Original",
    "gray": "2. Grayscale",
    "normalized": "3. Shadows removed",
    "blurred": "4. Gaussian blur",
    "threshold": "5. Otsu threshold",
    "inverted": "6. Inverted",
    "cleaned": "7. Lines/specks removed",
    "cropped": "8. Cropped",
    "resized": "9. 128x128 input",
}
GOOD, BAD = "#0aac23", "#dc3c3d"  # status colours, always shown with an icon + word


@st.cache_data(show_spinner="Analysing signatures...", max_entries=30)
def analyse(references: tuple, questioned) -> Prediction:
    """Run the models once per input; changing model or threshold reuses the result."""
    return predict(list(references), questioned)


st.set_page_config(page_title="Signature Forgery Detector", page_icon="✍️", layout="wide")
st.title("✍️ Signature Forgery Detector")
st.caption("Give one or more genuine reference signatures and a questioned one. A Siamese CNN and an "
           "HOG + SVM baseline compare them; by default the verdict combines both.")

if not models_available():
    st.error("Trained models were not found. Run `python data/prepare_real_data.py cedar`, "
             "`python -m src.baseline` and `python -m src.train` first (see README).")
    st.stop()

# ---- sidebar -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Verdict from", MODELS, format_func=lambda m: f"{m} (recommended)" if m == "Combined" else m,
                         help="Combined = average of the Siamese CNN and the SVM. On held-out writers it was "
                              "the most accurate (see README).")
    threshold_box = st.empty()  # filled in once the model's default threshold is known
    st.divider()
    st.caption("Models are trained on real CEDAR signatures (39 of its 55 writers; the others are kept "
               "for validation and testing). Upload several genuine references for a more reliable result.")
    st.caption("Research demo: not suitable for legal, banking or other real decisions.")

# ---- input -----------------------------------------------------------------------------------
demos = sorted(p.name for p in DEMO_DIR.glob("*.png"))
# Demo images are real CEDAR signatures that are not redistributed with the code; without them only uploads work.
options = ["Use demo images", "Upload my own"] if len(demos) >= 2 else ["Upload my own"]
source = st.radio("Input", options, horizontal=True)
if source == "Use demo images":
    c1, c2 = st.columns(2)
    ref_name = c1.selectbox("Reference (genuine)", demos, index=demos.index("demo_A_reference.png")
                            if "demo_A_reference.png" in demos else 0)
    q_name = c2.selectbox("Questioned", demos, index=demos.index("demo_A_forged.png")
                          if "demo_A_forged.png" in demos else 1)
    st.caption("Demo images are real CEDAR signatures from two writers the models never saw in training.")
    ref_src, q_src = (str(DEMO_DIR / ref_name),), str(DEMO_DIR / q_name)
else:
    c1, c2 = st.columns(2)
    up_ref = c1.file_uploader("Reference (genuine) signature(s) - several are better",
                              key="ref", accept_multiple_files=True)
    up_q = c2.file_uploader("Questioned signature", key="q")
    if not up_ref or up_q is None:
        st.info("Upload at least one reference and one questioned image (PNG, JPG, TIFF...). "
                "Tip: crop around the signature and leave a small margin.")
        st.stop()
    ref_src, q_src = tuple(f.getvalue() for f in up_ref), up_q.getvalue()

# ---- predict (friendly errors, no crash) ----------------------------------------------------
try:
    result = analyse(ref_src, q_src)
except ImageError as exc:
    st.warning(f"⚠️ {exc} Please use a clear picture of a signature on plain paper.")
    st.stop()
except Exception as exc:  # last-resort safety net
    st.error(f"Something went wrong while analysing the images: {exc}")
    st.stop()

# The slider only changes the decision rule, so the models do not need to run again.
default_thr = result.thresholds[model]
with threshold_box.container():
    threshold = st.slider(
        f"Decision threshold ({model})", 0.0, 1.0, float(round(default_thr, 2)), 0.01, key=f"thr_{model}",
        help="Probability needed to call a signature GENUINE. The default is the equal-error-rate "
             "point found on validation writers. Higher = stricter (fewer forgeries accepted, "
             "more genuine signatures rejected).",
    )
    st.caption(f"Validation equal-error-rate threshold: {default_thr:.2f}")
prob = result.probabilities[model]
label = label_for(prob, threshold)
confidence = prob if label == "GENUINE" else 1 - prob

# ---- verdict ----------------------------------------------------------------------------------
st.divider()
img_l, img_r, verdict = st.columns([1, 1, 1.1])
img_l.image(result.steps_reference["original"], caption=f"Reference ({result.n_references} used)", width="stretch")
img_r.image(result.steps_questioned["original"], caption="Questioned", width="stretch")
with verdict:
    colour, icon = (GOOD, "✓") if label == "GENUINE" else (BAD, "✗")
    st.markdown(
        f"<div style='background:{colour};color:white;padding:16px;border-radius:12px;"
        f"text-align:center;font-size:2rem;font-weight:700'>{icon} {label}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(f"**Confidence: {confidence:.0%}** ({model})")
    st.progress(float(confidence))
    st.caption(f"Genuine probability {prob:.1%} · threshold {threshold:.0%}")
    if is_borderline(prob, threshold):
        st.warning(f"Borderline: the genuine probability ({prob:.0%}) is close to the threshold "
                   f"({threshold:.0%}), so a small change would flip the verdict. Treat it as uncertain: "
                   "add more genuine references or use a clearer image.", icon="⚠️")
    verdicts = result.labels()
    verdicts[model] = label  # the chosen model follows the slider
    st.table(pd.DataFrame({
        "Model": list(MODELS),
        "Verdict": [verdicts[m] for m in MODELS],
        "Genuine prob.": [f"{result.probabilities[m]:.1%}" for m in MODELS],
        "Threshold": [f"{threshold if m == model else result.thresholds[m]:.2f}" for m in MODELS],
    }).set_index("Model"))

st.markdown("**Why?** " + result.explanation_for(model, threshold))

# ---- where do they differ? ---------------------------------------------------------------------
st.divider()
st.subheader("Where do they differ?")
c1, c2 = st.columns(2)
c1.image(result.overlay, width="content",
         caption="Overlay: blue = only in the reference, orange = only in the questioned, dark = both")
c2.image(result.heatmap, width="content",
         caption="Difference map (CNN): red parts look least like the reference, blue parts match it")
cues = pd.DataFrame(result.cues)
cues["Notable"] = cues["Notable"].map({True: "⚠ yes", False: ""})
st.dataframe(cues.set_index("Measurement"), width="stretch")  # full width, so no column is cut off
st.caption("Simple measurements for orientation only; the verdict comes from the models. "
           "With several references, the reference column is their average.")

# ---- preprocessing ---------------------------------------------------------------------------------
st.divider()
st.subheader("Preprocessing steps")
for title, steps in (("Reference", result.steps_reference), ("Questioned", result.steps_questioned)):
    st.markdown(f"**{title}**")
    cols = st.columns(len(STEP_TITLES))
    for col, (key, caption) in zip(cols, STEP_TITLES.items()):
        img = steps[key]
        if img.dtype != np.uint8:  # the final float image -> displayable
            img = (img * 255).astype(np.uint8)
        col.image(img, caption=caption, width="stretch")
