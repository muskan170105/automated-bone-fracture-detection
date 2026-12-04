
"""About the project."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.utils import (
    html,
    page_header,
    render_disclaimer,
    setup_page
)

setup_page("About Project", "ℹ️")

st.markdown("""
<style>
[data-testid="stMetricValue"] {
    color: #0875d1 !important;
}
[data-testid="stMetricLabel"] {
    color: #52647a !important;
}

.metric-card {
    background: white;
    border: 1px solid #dce5f0;
    border-radius: 12px;
    padding: 20px;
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
    font-size: 30px;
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

page_header(
    "About the Project",
    "Problem, approach, data, limitations and future scope."
)


def card(icon, title, body):
    html(
        f'<div class="card"><div class="icon">{icon}</div>'
        f'<h3>{title}</h3><p>{body}</p></div>'
    )


# Problem and solution
a, b = st.columns(2)

with a:
    card(
        "🩺",
        "Problem statement",
        "Fractures, especially small or hairline ones, can be missed "
        "on busy shifts. A second-reader tool that flags suspicious "
        "regions could support radiologists and emergency clinicians."
    )

with b:
    card(
        "💡",
        "Proposed solution",
        "Fine-tune a lightweight YOLOv8-Nano object detector on "
        "annotated X-rays and expose it through an easy web interface "
        "with transparent evaluation."
    )

st.write("")

# Methodology
st.markdown("### Methodology")

st.markdown("""
1. Verify that the dataset has real bounding-box annotations.
2. Validate images and labels and convert annotations to YOLO format.
3. Split train/validation/test by group to avoid data leakage.
4. Fine-tune pretrained YOLOv8-Nano with X-ray-appropriate augmentation.
5. Tune confidence and NMS-IoU on validation data.
6. Evaluate on the unseen test dataset using precision, recall and mAP.
""")

# Architecture
st.markdown("### YOLOv8-Nano Architecture")

st.markdown("""
YOLOv8 is a single-stage, anchor-free object detector.

- **Backbone:** Extracts features from the X-ray image.
- **Neck:** Combines features at multiple scales.
- **Detection head:** Predicts bounding boxes and class probabilities.

The Nano variant is lightweight and suitable for relatively fast inference.
Small fractures can be difficult to detect because they occupy fewer pixels.
""")

# Dataset information
st.markdown("### Dataset Information")

dataset_report = {
    "images_found": 4148,
    "images_used": 4148,
    "classes": [
        "elbow positive",
        "fingers positive",
        "forearm fracture",
        "humerus fracture",
        "humerus",
        "shoulder fracture",
        "wrist positive"
    ],
    "splits": {
        "train": {
            "images": 2904,
            "positive": 1473,
            "negative": 1431,
            "boxes": 1698
        },
        "val": {
            "images": 623,
            "positive": 290,
            "negative": 333,
            "boxes": 343
        },
        "test": {
            "images": 621,
            "positive": 297,
            "negative": 324,
            "boxes": 347
        }
    },
    "split_method": "Grouped augmentation-source split, seed=42"
}

st.json(dataset_report)

st.caption(
    "Dataset: Bone Fracture Detection (Roboflow). "
    "Segmentation annotations were converted into YOLO bounding boxes."
)


# Model performance - Image-level evaluation
st.markdown("### Model Performance")

st.caption("Image-level evaluation • Historical baseline")

performance_metrics = [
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

metric_cols = st.columns(2)

for i, (label, value, description) in enumerate(performance_metrics):
    with metric_cols[i % 2]:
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


# Technology stack
st.markdown("### Technology Stack")

html(
    '<div class="chips">' +
    "".join(
        f"<span>{tech}</span>"
        for tech in [
            "Python",
            "PyTorch",
            "Ultralytics YOLOv8n",
            "OpenCV",
            "NumPy",
            "Pandas",
            "scikit-learn",
            "Matplotlib",
            "Streamlit",
            "Plotly",
            "Google Colab"
        ]
    ) +
    "</div>"
)

# Limitations
st.markdown("### Limitations")

st.markdown("""
- Not clinically validated; trained on a public dataset.
- Dataset annotations may contain noise or duplicates.
- Some predictions may be incorrect or poorly localized.
- Rare classes have insufficient training examples.
- Hairline fracture detection is not claimed.
- A no-detection result does not exclude a fracture.
""")

# Future scope
st.markdown("### Future Scope")

st.markdown("""
- Expert-reviewed annotations and improved dataset quality.
- Better class balancing and fracture localization.
- External dataset validation.
- Higher-resolution training and tiled inference.
- Body-part classification and uncertainty estimation.
- DICOM image support and permanent hosting.
""")

render_disclaimer()
