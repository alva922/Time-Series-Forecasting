import plotly.graph_objects as go
import math

# ---------------------------------------------------------
# 1. CLASS NODES AND POSITIONS
# ---------------------------------------------------------

nodes = {
    "C1": "Class 1\nClassical Statistics\n& Econometrics",
    "C2": "Class 2\nMachine Learning\n& Forecasting",
    "C3": "Class 3\nDeep Learning &\nNeural Forecasting",
    "C4": "Class 4\nSpecialized Forecasting\nFrameworks",
    "C5": "Class 5\nSignal Processing,\nAnalysis & Anomaly Detection"
}

positions = {
    "C1": (0.0, 3.5),
    "C2": (0.0, 1.8),
    "C3": (0.0, 0.0),
    "C4": (2.8, 1.8),
    "C5": (2.8, 0.0)
}

# Rectangular node dimensions
NODE_WIDTH = 2.3
NODE_HEIGHT = 0.85

# ---------------------------------------------------------
# 2. CLASS-LEVEL RELATIONSHIPS
# ---------------------------------------------------------

edges = [
    ("C1", "C2", "Strong"),
    ("C1", "C3", "Moderate"),
    ("C1", "C4", "Strong"),
    ("C1", "C5", "Moderate"),
    ("C2", "C3", "Strong"),
    ("C2", "C4", "Strong"),
    ("C2", "C5", "Strong"),
    ("C3", "C4", "Strong"),
    ("C3", "C5", "Moderate"),
    ("C4", "C5", "Moderate")
]

# Relationship styling
edge_styles = {
    "Strong": {
        "color": "#2563EB",
        "width": 4
    },
    "Moderate": {
        "color": "#94A3B8",
        "width": 2
    }
}

# ---------------------------------------------------------
# 3. FIGURE
# ---------------------------------------------------------

fig = go.Figure()

# ---------------------------------------------------------
# 4. DRAW RELATIONSHIP ARROWS
#    Arrows terminate at rectangle boundaries.
# ---------------------------------------------------------

for source, target, strength in edges:

    x1, y1 = positions[source]
    x2, y2 = positions[target]

    dx = x2 - x1
    dy = y2 - y1

    distance = math.sqrt(dx**2 + dy**2)

    # Unit direction vector
    ux = dx / distance
    uy = dy / distance

    # Distance from node center to rectangle boundary
    source_scale = min(
        (NODE_WIDTH / 2) / abs(ux) if ux != 0 else float("inf"),
        (NODE_HEIGHT / 2) / abs(uy) if uy != 0 else float("inf")
    )

    target_scale = min(
        (NODE_WIDTH / 2) / abs(ux) if ux != 0 else float("inf"),
        (NODE_HEIGHT / 2) / abs(uy) if uy != 0 else float("inf")
    )

    # Start and end points at rectangle edges
    start_x = x1 + ux * source_scale
    start_y = y1 + uy * source_scale

    end_x = x2 - ux * target_scale
    end_y = y2 - uy * target_scale

    style = edge_styles[strength]

    fig.add_annotation(
        x=end_x,
        y=end_y,
        ax=start_x,
        ay=start_y,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=2,
        arrowsize=1.3,
        arrowwidth=style["width"],
        arrowcolor=style["color"],
        text=""
    )

# ---------------------------------------------------------
# 5. DRAW RECTANGULAR NODES
# ---------------------------------------------------------

node_colors = {
    "C1": "#1D4ED8",
    "C2": "#0F766E",
    "C3": "#7C3AED",
    "C4": "#B45309",
    "C5": "#475569"
}

for node, label in nodes.items():

    x, y = positions[node]

    # Rectangle
    fig.add_shape(
        type="rect",
        x0=x - NODE_WIDTH / 2,
        x1=x + NODE_WIDTH / 2,
        y0=y - NODE_HEIGHT / 2,
        y1=y + NODE_HEIGHT / 2,
        fillcolor=node_colors[node],
        line=dict(color="white", width=2),
        layer="above"
    )

    # Centered node label
    fig.add_annotation(
        x=x,
        y=y,
        text=f"<b>{label}</b>",
        showarrow=False,
        font=dict(
            family="Arial",
            size=12,
            color="white"
        ),
        align="center",
        xanchor="center",
        yanchor="middle"
    )

# ---------------------------------------------------------
# 6. LEGEND
# ---------------------------------------------------------

fig.add_annotation(
    x=0.02,
    y=-0.16,
    xref="paper",
    yref="paper",
    text=(
        "<b>Legend</b><br>"
        "<span style='color:#2563EB; font-size:26px; font-weight:bold;'>━━━</span> "
        "<b>Strong</b> — Major methodological or ecosystem relationship.<br>"
        "<span style='color:#94A3B8; font-size:26px; font-weight:bold;'>━━━</span> "
        "<b>Moderate</b> — Complementary methods or more selective integration."
    ),
    showarrow=False,
    align="left",
    xanchor="left",
    yanchor="top",
    font=dict(
        family="Arial",
        size=13,
        color="#334155"
    ),
    bgcolor="white",
    bordercolor="#CBD5E1",
    borderwidth=1,
    borderpad=10
)

# ---------------------------------------------------------
# 7. LAYOUT
# ---------------------------------------------------------

fig.update_layout(
    title=dict(
        text="<b>Python Time-Series Library Classes: Dependency Network</b>",
        x=0.5,
        xanchor="center",
        font=dict(size=21)
    ),
    width=1600,
    height=1150,
    showlegend=False,
    template="plotly_white",
    margin=dict(
        l=100,
        r=100,
        t=110,
        b=230
    ),
    xaxis=dict(
        visible=False,
        range=[-1.8, 4.6],
        fixedrange=True
    ),
    yaxis=dict(
        visible=False,
        range=[-1.0, 4.5],
        fixedrange=True,
        scaleanchor="x",
        scaleratio=1
    ),
    plot_bgcolor="white",
    paper_bgcolor="white"
)

# ---------------------------------------------------------
# 8. EXPORT AND DISPLAY
# ---------------------------------------------------------

fig.write_html(
    "python_timeseries_class_dependency_network.html",
    include_plotlyjs="cdn"
)

fig.show()
