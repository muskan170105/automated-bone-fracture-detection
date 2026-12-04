
import streamlit as st

from src.utils import setup_page, page_header, render_disclaimer

setup_page("Model Performance", "📊")

page_header(
    "Model Performance",
    "Image-level evaluation • Historical baseline"
)

st.markdown("""
<style>
.metric-card {
    background: white;
    border: 1px solid #dce5f0;
    border-radius: 12px;
    padding: 22px;
    min-height: 155px;
    margin-bottom: 14px;
}

.metric-label {
    color: #52647a;
    font-size: 15px;
    margin-bottom: 10px;
}

.metric-value {
    color: #0875d1;
    font-size: 32px;
    font-weight: 700;
    margin-bottom: 8px;
}

.metric-description {
    color: #52647a;
    font-size: 12px;
    line-height: 1.5;
}
</style>
""", unsafe_allow_html=True)

st.markdown("### Image-Level Evaluation Metrics")

metrics = [
    (
        "Accuracy",
        "77.13%",
        "Proportion of images correctly classified as positive or negative."
    ),
    (
        "Precision",
        "75.92%",
        "Of images predicted positive, the proportion that were truly positive."
    ),
    (
        "Recall / Sensitivity",
        "76.43%",
        "Of truly positive images, the proportion correctly identified."
    ),
    (
        "F1-score",
        "76.17%",
        "Harmonic mean of image-level precision and recall."
    )
]

cols = st.columns(2)

for i, (label, value, description) in enumerate(metrics):
    with cols[i % 2]:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-description">{description}</div>
        </div>
        """, unsafe_allow_html=True)

st.caption(
    "Provenance: These image-level figures are from a historical "
    "8,296-image evaluation run, not verified for the current "
    "4,148-image six-class dataset. Separate historical detection "
    "metrics: precision 23.23%, recall 21.95%, "
    "mAP@50 15.43%, mAP@50–95 4.56%."
)

st.info(
    "This is an experimental research prototype. "
    "It is not clinically validated for medical diagnosis."
)

render_disclaimer()
