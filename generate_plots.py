from pathlib import Path
import plotly.graph_objects as go
import pandas as pd

MEDIA_DIR = Path("media")
MEDIA_DIR.mkdir(exist_ok=True)

# -------------------------------------------------------------
# UNIFIED COLOR PALETTE & STYLING
# -------------------------------------------------------------
COLOR_PRIMARY = "#1F3A60"   # Deep Navy (Precision / BiLSTM)
COLOR_SECONDARY = "#4A6FA5" # Slate Blue (Recall / BioBERT)
COLOR_ACCENT = "#D96B43"    # Warm Terracotta (F1 / PubMedBERT)
COLOR_HIGHLIGHT = "#2E8B7A" # Deep Teal (Ensemble)
COLOR_MUTED = "#E8ECEF"     # Subdued Gray for IAA band

BASE_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Charter, Palatino, serif", size=13, color="#2B2D42"),
    plot_bgcolor="white",
    paper_bgcolor="white",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.04,
        xanchor="right",
        x=1,
        font=dict(size=12),
        bgcolor="rgba(255,255,255,0.8)"
    )
)

AXIS_STYLE = dict(
    linecolor="#CFD8DC",
    linewidth=1,
    ticks="outside",
    ticklen=4,
    tickcolor="#CFD8DC"
)

# -------------------------------------------------------------
# FIGURE 1: Overall Modeling Paradigm Comparison
# -------------------------------------------------------------
data_models = [
    {"Model": "Lexical Baseline", "Precision": 0.412, "Recall": 0.375, "F1": 0.393},
    {"Model": "BiLSTM-CRF", "Precision": 0.677, "Recall": 0.600, "F1": 0.636},
    {"Model": "Llama 3.1 8B (3-Shot)", "Precision": 0.357, "Recall": 0.351, "F1": 0.354},
    {"Model": "BioBERT v1", "Precision": 0.614, "Recall": 0.644, "F1": 0.629},
    {"Model": "BioBERT v2 + CRF", "Precision": 0.649, "Recall": 0.683, "F1": 0.666},
    {"Model": "BioBERT v2", "Precision": 0.653, "Recall": 0.696, "F1": 0.674},
    {"Model": "PubMedBERT", "Precision": 0.691, "Recall": 0.733, "F1": 0.711},
    {"Model": "Weighted Ensemble", "Precision": 0.716, "Recall": 0.714, "F1": 0.715},
]
df_models = pd.DataFrame(data_models)

fig1 = go.Figure()

fig1.add_trace(go.Bar(
    x=df_models["Model"],
    y=df_models["Precision"],
    name="Micro Precision",
    marker_color=COLOR_PRIMARY,
    marker_line_width=0
))

fig1.add_trace(go.Bar(
    x=df_models["Model"],
    y=df_models["Recall"],
    name="Micro Recall",
    marker_color=COLOR_SECONDARY,
    marker_line_width=0
))

fig1.add_trace(go.Bar(
    x=df_models["Model"],
    y=df_models["F1"],
    name="Micro F1",
    marker_color=COLOR_ACCENT,
    marker_line_width=0
))

# Human Inter-Annotator Agreement reference band (0.65 - 0.77)
fig1.add_hrect(
    y0=0.65, y1=0.77,
    fillcolor=COLOR_MUTED,
    opacity=0.6,
    line_width=0,
    annotation_text="Clinical Human Agreement Ceiling (0.65 - 0.77 F1)",
    annotation_position="top left",
    annotation_font_size=11,
    annotation_font_color="#546E7A"
)

fig1.update_layout(
    **BASE_LAYOUT,
    barmode="group",
    bargap=0.26,
    bargroupgap=0.08,
    yaxis=dict(
        **AXIS_STYLE,
        title="Score",
        range=[0.0, 0.85],
        gridcolor="#ECEFF1",
        zerolinecolor="#CFD8DC"
    ),
    xaxis=dict(
        **AXIS_STYLE,
        tickangle=-20,
        showgrid=False
    ),
    margin=dict(l=55, r=30, t=50, b=90),
    width=900,
    height=480
)

# -------------------------------------------------------------
# FIGURE 2: Fine-Grained Class Breakdown
# -------------------------------------------------------------
classes = ["Drug", "ADR", "Disease", "Finding", "Symptom"]
models_class_f1 = {
    "BiLSTM-CRF": ([0.879, 0.606, 0.242, 0.000, 0.380], COLOR_PRIMARY),
    "BioBERT v2": ([0.922, 0.670, 0.187, 0.296, 0.321], COLOR_SECONDARY),
    "PubMedBERT": ([0.931, 0.710, 0.211, 0.282, 0.651], COLOR_ACCENT),
    "Weighted Ensemble": ([0.926, 0.709, 0.123, 0.232, 0.519], COLOR_HIGHLIGHT)
}

fig2 = go.Figure()

for name, (scores, color) in models_class_f1.items():
    fig2.add_trace(go.Bar(
        x=classes,
        y=scores,
        name=name,
        marker_color=color,
        marker_line_width=0
    ))

fig2.update_layout(
    **BASE_LAYOUT,
    barmode="group",
    bargap=0.24,
    bargroupgap=0.08,
    yaxis=dict(
        **AXIS_STYLE,
        title="Class F1 Score",
        range=[0.0, 1.0],
        gridcolor="#ECEFF1",
        zerolinecolor="#CFD8DC"
    ),
    xaxis=dict(
        **AXIS_STYLE,
        title="Target Clinical Entity",
        showgrid=False
    ),
    margin=dict(l=55, r=30, t=50, b=60),
    width=850,
    height=450
)

# Export figures to media/
fig1.write_image(MEDIA_DIR / "model_comparison.pdf")
fig1.write_image(MEDIA_DIR / "model_comparison.png", scale=3)
fig2.write_image(MEDIA_DIR / "class_performance.pdf")
fig2.write_image(MEDIA_DIR / "class_performance.png", scale=3)

print("Export complete:")
print(f" - {MEDIA_DIR / 'model_comparison.pdf'}")
print(f" - {MEDIA_DIR / 'class_performance.pdf'}")