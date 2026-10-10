"""
Two additional charts that complement generate_plots.py:
  1. Strict vs. Relaxed F1 comparison (test set)
  2. Publication-style PRR signal-detection bubble chart
"""

from pathlib import Path
import pandas as pd
import plotly.graph_objects as go

MEDIA_DIR = Path("media")
MEDIA_DIR.mkdir(exist_ok=True)

# -------------------------------------------------------------
# Color Palette
# -------------------------------------------------------------
COLOR_PRIMARY = "#1F3A60"
COLOR_SECONDARY = "#4A6FA5"
COLOR_ACCENT = "#D96B43"
COLOR_HIGHLIGHT = "#2E8B7A"
COLOR_SIGNAL = "#C0392B"     # Flagged safety signal
COLOR_NO_SIGNAL = "#94A3B8"  # Below threshold

BASE_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Charter, Palatino, serif", size=13, color="#2B2D42"),
    plot_bgcolor="white",
    paper_bgcolor="white",
)

AXIS_STYLE = dict(linecolor="#CFD8DC", linewidth=1, ticks="outside", ticklen=4, tickcolor="#CFD8DC")

# -------------------------------------------------------------
# FIGURE 3: Strict vs. Relaxed F1 (test set)
# -------------------------------------------------------------
STRICT_RELAXED_DATA = [
    {"Model": "BiLSTM-CRF", "Strict": 0.572, "Relaxed": 0.743},
    {"Model": "BioBERT v2", "Strict": 0.645, "Relaxed": 0.796},
    {"Model": "PubMedBERT", "Strict": 0.659, "Relaxed": 0.806},
    {"Model": "Weighted Ensemble", "Strict": 0.666, "Relaxed": 0.814},
]
df_sr = pd.DataFrame(STRICT_RELAXED_DATA)

fig3 = go.Figure()
fig3.add_trace(go.Bar(
    x=df_sr["Model"], y=df_sr["Strict"], name="Strict F1",
    marker_color=COLOR_PRIMARY, marker_line_width=0
))
fig3.add_trace(go.Bar(
    x=df_sr["Model"], y=df_sr["Relaxed"], name="Relaxed F1",
    marker_color=COLOR_ACCENT, marker_line_width=0
))
fig3.update_layout(
    **BASE_LAYOUT,
    barmode="group",
    bargap=0.3,
    bargroupgap=0.1,
    legend=dict(
        orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1,
        font=dict(size=12), bgcolor="rgba(255,255,255,0.8)"
    ),
    yaxis=dict(**AXIS_STYLE, title="F1 Score", range=[0.0, 1.0], gridcolor="#ECEFF1"),
    xaxis=dict(**AXIS_STYLE, tickangle=-15, showgrid=False),
    title=dict(text="Strict vs. Relaxed Boundary Matching (Held-Out Test Set)", font=dict(size=15)),
    margin=dict(l=55, r=30, t=60, b=70),
    width=800,
    height=440,
)

# -------------------------------------------------------------
# FIGURE 4: PRR signal-detection bubble chart (Refined Style)
# -------------------------------------------------------------
prr_path = Path("out/prr_table.csv")
if prr_path.exists():
    df_prr = pd.read_csv(prr_path)
else:
    df_prr = pd.DataFrame([
        {"drug": "crestor", "adr": "pain", "co_reports": 3, "prr": 4.58, "chi2": 5.66, "signal": True},
        {"drug": "liptor", "adr": "headaches", "co_reports": 2, "prr": 8.09, "chi2": 5.40, "signal": True},
        {"drug": "voltaren", "adr": "diarrhea", "co_reports": 2, "prr": 5.59, "chi2": 2.97, "signal": False},
        {"drug": "lipitor", "adr": "hands", "co_reports": 6, "prr": 2.79, "chi2": 1.46, "signal": False},
        {"drug": "lipitor", "adr": "pain", "co_reports": 19, "prr": 1.95, "chi2": 3.12, "signal": False},
        {"drug": "lipitor", "adr": "fatigue", "co_reports": 10, "prr": 2.10, "chi2": 1.80, "signal": False},
    ])

df_prr["label"] = df_prr["drug"].str.title() + " + " + df_prr["adr"]

df_signals = df_prr[df_prr["signal"] == True].copy()
df_nosignal = df_prr[df_prr["signal"] == False].copy()

fig4 = go.Figure()

max_x = max(df_prr["co_reports"].max() + 2, 22)
max_y = max(df_prr["prr"].max() + 1.5, 10)

# Shaded background region for safety signal zone (PRR >= 2.0, a >= 1.8)
fig4.add_shape(
    type="rect",
    x0=1.8, y0=2.0, x1=max_x, y1=max_y,
    fillcolor="rgba(192, 57, 43, 0.04)",
    line=dict(width=0),
    layer="below"
)

# 1. Non-signal points
fig4.add_trace(go.Scatter(
    x=df_nosignal["co_reports"],
    y=df_nosignal["prr"],
    mode="markers",
    name="Sub-threshold / Non-Signal",
    marker=dict(
        size=df_nosignal["chi2"].clip(lower=2),
        sizemode="area",
        sizeref=2. * max(df_prr["chi2"].max(), 1.0) / (32. ** 2),
        sizemin=5,
        color="#94A3B8",
        opacity=0.6,
        line=dict(width=1, color="white")
    ),
    hovertemplate="<b>%{customdata}</b><br>Co-reports: %{x}<br>PRR: %{y:.2f}<extra></extra>",
    customdata=df_nosignal["label"],
))

# 2. Flagged Signal points
fig4.add_trace(go.Scatter(
    x=df_signals["co_reports"],
    y=df_signals["prr"],
    mode="markers",
    name="Flagged Safety Signal (PRR ≥ 2, χ² ≥ 4)",
    marker=dict(
        size=df_signals["chi2"],
        sizemode="area",
        sizeref=2. * max(df_prr["chi2"].max(), 1.0) / (32. ** 2),
        sizemin=10,
        color=COLOR_SIGNAL,
        opacity=0.9,
        line=dict(width=1.5, color="#7B1E14")
    ),
    hovertemplate="<b>%{customdata}</b><br>Co-reports: %{x}<br>PRR: %{y:.2f}<extra></extra>",
    customdata=df_signals["label"],
))

# Selective clean annotations for flagged signals only
for _, row in df_signals.iterrows():
    fig4.add_annotation(
        x=row["co_reports"],
        y=row["prr"],
        text=f"<b>{row['label']}</b><br>PRR={row['prr']:.1f}, χ²={row['chi2']:.1f}",
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=1.2,
        arrowcolor="#C0392B",
        ax=45,
        ay=-35,
        font=dict(size=11, color="#7B1E14", family="Charter, Palatino, serif"),
        bgcolor="rgba(255, 255, 255, 0.9)",
        bordercolor="#E2847A",
        borderwidth=1,
        borderpad=4
    )

fig4.add_hline(
    y=2.0, line_dash="dash", line_color="#78909C", line_width=1.2,
    annotation_text="PRR = 2.0 Threshold", annotation_position="top right",
    annotation_font_size=11, annotation_font_color="#546E7A"
)

fig4.update_layout(
    **BASE_LAYOUT,
    legend=dict(
        orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
        font=dict(size=11), bgcolor="rgba(255, 255, 255, 0.9)"
    ),
    yaxis=dict(
        **AXIS_STYLE,
        title="Proportional Reporting Ratio (PRR)",
        range=[0, max_y],
        gridcolor="#F1F5F9"
    ),
    xaxis=dict(
        **AXIS_STYLE,
        title="Co-occurring Mentions (a)",
        range=[0, max_x],
        gridcolor="#F1F5F9"
    ),
    title=dict(
        text="<b>Post-Market Disproportionality Signal Detection</b><br>"
             "<span style='font-size:12px; color:#64748B;'>Bubble area corresponds to Yates-corrected χ² value. Shaded region indicates signal criteria.</span>",
        x=0, y=0.96, font=dict(size=15)
    ),
    margin=dict(l=65, r=40, t=110, b=65),
    width=880,
    height=500,
)

# -------------------------------------------------------------
# Export
# -------------------------------------------------------------
fig3.write_image(MEDIA_DIR / "strict_vs_relaxed.pdf")
fig3.write_image(MEDIA_DIR / "strict_vs_relaxed.png", scale=3)
fig4.write_image(MEDIA_DIR / "prr_signal_detection.pdf")
fig4.write_image(MEDIA_DIR / "prr_signal_detection.png", scale=3)

print("Export complete:")
print(f" - {MEDIA_DIR / 'strict_vs_relaxed.pdf'}")
print(f" - {MEDIA_DIR / 'prr_signal_detection.pdf'}")