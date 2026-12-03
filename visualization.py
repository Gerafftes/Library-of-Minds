"""Interactive inspection of individual weight matrices."""

import numpy as np
import plotly.graph_objects as go

from model import Mind


def visualize_weights(model: Mind, name: str = "token_embedding.weight") -> go.Figure:
    weights = model.get_parameter(name).detach().cpu().numpy()
    limit = float(np.max(np.abs(weights))) or 1.0
    figure = go.Figure(
        go.Heatmap(
            z=weights,
            zmin=-limit,
            zmax=limit,
            colorscale=[(0.0, "#55abd8"), (0.5, "#141f2b"), (1.0, "#efb16b")],
            colorbar={"title": "Weight", "thickness": 10},
            hovertemplate="Row %{y}<br>Column %{x}<br>Weight %{z:.7g}<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_dark",
        height=400,
        margin={"l": 10, "r": 10, "t": 12, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Column index",
        yaxis_title="Row index",
    )
    figure.update_yaxes(autorange="reversed")
    return figure
