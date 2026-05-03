"""
Plotly figure builders for the Streamlit UI.

Two main plots:
  • render_geometry  — bare structure for the editing tabs
  • render_results   — undeformed (ghost) + deformed (color-coded by stress/FOS)
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from truss.analysis import MemberResult
from truss.core import Truss


SUPPORT_SYMBOLS = {
    "pin": ("triangle-up", "#f59e0b"),
    "roller-x": ("circle", "#10b981"),
    "roller-y": ("diamond", "#10b981"),
}


def _node_arrays(truss: Truss):
    xs = np.array([n.x for n in truss.nodes])
    ys = np.array([n.y for n in truss.nodes])
    return xs, ys


def _structure_extent(truss: Truss) -> float:
    xs, ys = _node_arrays(truss)
    if xs.size == 0:
        return 1.0
    span = max(float(np.ptp(xs)), float(np.ptp(ys)))
    return span if span > 0 else 1.0


def render_geometry(truss: Truss, *, show_loads: bool = True,
                    show_supports: bool = True) -> go.Figure:
    fig = go.Figure()
    if not truss.nodes:
        fig.update_layout(template="plotly_dark", height=520,
                          title="Add nodes in the Geometry tab to begin")
        return fig

    # members
    for m in truss.members:
        n1, n2 = truss.node(m.start), truss.node(m.end)
        fig.add_trace(go.Scatter(
            x=[n1.x, n2.x], y=[n1.y, n2.y],
            mode="lines",
            line=dict(color="#94a3b8", width=4),
            hovertemplate=(f"<b>Member {m.id}</b><br>"
                           f"{m.start} → {m.end}<br>"
                           f"{m.material}<br>{m.section}<extra></extra>"),
            showlegend=False,
        ))
        # member id label at midpoint
        fig.add_annotation(x=(n1.x + n2.x) / 2, y=(n1.y + n2.y) / 2,
                           text=f"<b>{m.id}</b>",
                           bgcolor="rgba(15,23,42,0.7)",
                           bordercolor="#475569", borderwidth=1,
                           font=dict(size=11, color="#e2e8f0"),
                           showarrow=False)

    # nodes
    xs, ys = _node_arrays(truss)
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text",
        marker=dict(size=14, color="#0ea5e9",
                    line=dict(color="#0c4a6e", width=2)),
        text=[str(n.id) for n in truss.nodes],
        textposition="top center",
        textfont=dict(size=12, color="#f1f5f9"),
        hovertemplate=("<b>Node %{text}</b><br>(%{x:.3f}, %{y:.3f}) m"
                       "<extra></extra>"),
        showlegend=False,
    ))

    extent = _structure_extent(truss)

    # supports — bigger glyphs offset slightly below the node
    if show_supports:
        for n in truss.nodes:
            if n.support == "free":
                continue
            sym, col = SUPPORT_SYMBOLS.get(n.support, ("square", "#f59e0b"))
            fig.add_trace(go.Scatter(
                x=[n.x], y=[n.y - extent * 0.025],
                mode="markers",
                marker=dict(symbol=sym, size=22, color=col,
                            line=dict(color="#0c0a09", width=1)),
                hovertemplate=f"Support: {n.support}<extra></extra>",
                showlegend=False,
            ))

    # load arrows
    if show_loads:
        loads = [(n, n.fx, n.fy) for n in truss.nodes
                 if abs(n.fx) > 0 or abs(n.fy) > 0]
        if loads:
            max_mag = max((fx ** 2 + fy ** 2) ** 0.5 for _, fx, fy in loads) or 1.0
            arrow_len = extent * 0.18
            for n, fx, fy in loads:
                mag = (fx ** 2 + fy ** 2) ** 0.5
                if mag == 0:
                    continue
                ux, uy = fx / mag, fy / mag
                scale = arrow_len * (mag / max_mag) ** 0.4
                fig.add_annotation(
                    x=n.x, y=n.y,
                    ax=n.x - ux * scale, ay=n.y - uy * scale,
                    xref="x", yref="y", axref="x", ayref="y",
                    arrowhead=3, arrowsize=1.4, arrowwidth=2,
                    arrowcolor="#ef4444",
                )
                fig.add_annotation(
                    x=n.x - ux * scale, y=n.y - uy * scale,
                    text=f"<b>{mag/1000:.1f} kN</b>",
                    showarrow=False,
                    font=dict(size=11, color="#fecaca"),
                    bgcolor="rgba(127,29,29,0.6)",
                    bordercolor="#ef4444", borderwidth=1,
                )

    fig.update_layout(
        template="plotly_dark",
        height=560,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis=dict(title="x (m)", scaleanchor="y", scaleratio=1,
                   gridcolor="#1f2937", zerolinecolor="#334155"),
        yaxis=dict(title="y (m)", gridcolor="#1f2937", zerolinecolor="#334155"),
        plot_bgcolor="#0b1220",
        paper_bgcolor="#0b1220",
    )
    return fig


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*[max(0, min(255, int(v))) for v in rgb])


def _interp_color(stops: list[tuple[float, str]], t: float) -> str:
    t = max(0.0, min(1.0, t))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t0 <= t <= t1:
            r0, g0, b0 = _hex_to_rgb(c0)
            r1, g1, b1 = _hex_to_rgb(c1)
            f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            return _rgb_to_hex((r0 + (r1 - r0) * f,
                                g0 + (g1 - g0) * f,
                                b0 + (b1 - b0) * f))
    return stops[-1][1]


_RDBU_R = [
    (0.0, "#1e3a8a"), (0.25, "#3b82f6"), (0.5, "#f1f5f9"),
    (0.75, "#f87171"), (1.0, "#7f1d1d"),
]
_FOS_SCALE = [
    (0.0, "#7f1d1d"), (0.2, "#dc2626"), (0.4, "#f59e0b"),
    (0.6, "#facc15"), (0.8, "#84cc16"), (1.0, "#16a34a"),
]


def render_results(truss: Truss, U: np.ndarray, results: list[MemberResult],
                   *, scale: float = 1.0, color_by: str = "stress") -> go.Figure:
    """color_by: 'stress' | 'force' | 'fos'."""
    fig = go.Figure()
    if not truss.nodes:
        return fig

    xs0 = np.array([n.x for n in truss.nodes])
    ys0 = np.array([n.y for n in truss.nodes])
    ux = U[0::2]
    uy = U[1::2]
    xs1 = xs0 + ux * scale
    ys1 = ys0 + uy * scale

    # ghost undeformed members
    for m in truss.members:
        n1, n2 = m.start - 1, m.end - 1
        fig.add_trace(go.Scatter(
            x=[xs0[n1], xs0[n2]], y=[ys0[n1], ys0[n2]],
            mode="lines",
            line=dict(color="rgba(148,163,184,0.35)", width=1.5, dash="dot"),
            hoverinfo="skip", showlegend=False,
        ))

    # color values + scale config
    if color_by == "stress":
        vals = np.array([r.sigma / 1e6 for r in results])  # MPa
        cbar_title = "σ (MPa)"
        amax = max(float(np.max(np.abs(vals))), 1e-9)
        cmin, cmax = -amax, amax
        scale_stops = _RDBU_R
        plotly_cs = "RdBu_r"
    elif color_by == "force":
        vals = np.array([r.P / 1000 for r in results])  # kN
        cbar_title = "P (kN)"
        amax = max(float(np.max(np.abs(vals))), 1e-9)
        cmin, cmax = -amax, amax
        scale_stops = _RDBU_R
        plotly_cs = "RdBu_r"
    else:  # fos
        vals = np.array([min(r.governing_fos, 5.0) for r in results])
        cbar_title = "FOS (capped at 5)"
        cmin, cmax = 0.0, 5.0
        scale_stops = _FOS_SCALE
        plotly_cs = [[s[0], s[1]] for s in _FOS_SCALE]

    max_force = max((abs(r.P) for r in results), default=1.0) or 1.0

    # one trace per member, line color sampled from the chosen scale
    for r, m, v in zip(results, truss.members, vals):
        n1, n2 = m.start - 1, m.end - 1
        t = (v - cmin) / (cmax - cmin) if cmax > cmin else 0.5
        line_col = _interp_color(scale_stops, t)
        thickness = 3 + 6 * (abs(r.P) / max_force)
        hover = (
            f"<b>Member {m.id}</b> ({m.start}→{m.end})<br>"
            f"L = {r.L:.3f} m, θ = {r.theta_deg:.1f}°<br>"
            f"P = {r.P/1000:.2f} kN ({'T' if r.is_tension else 'C'})<br>"
            f"σ = {r.sigma/1e6:.2f} MPa<br>"
            f"ε = {r.strain*1e3:.3f} ‰<br>"
            f"FOS = {r.governing_fos:.2f} — {r.status}<extra></extra>"
        )
        fig.add_trace(go.Scatter(
            x=[xs1[n1], xs1[n2]], y=[ys1[n1], ys1[n2]],
            mode="lines",
            line=dict(width=thickness, color=line_col),
            hovertemplate=hover,
            showlegend=False,
        ))

    # midpoint markers carry the colorbar (one trace driving the legend)
    midx = [(xs1[m.start - 1] + xs1[m.end - 1]) / 2 for m in truss.members]
    midy = [(ys1[m.start - 1] + ys1[m.end - 1]) / 2 for m in truss.members]
    fig.add_trace(go.Scatter(
        x=midx, y=midy, mode="markers",
        marker=dict(size=10, color=vals, colorscale=plotly_cs,
                    cmin=cmin, cmax=cmax, showscale=True,
                    colorbar=dict(title=cbar_title, thickness=14, len=0.7),
                    line=dict(color="#0b1220", width=1)),
        hoverinfo="skip", showlegend=False,
    ))

    # deformed nodes
    fig.add_trace(go.Scatter(
        x=xs1, y=ys1, mode="markers+text",
        marker=dict(size=12, color="#facc15",
                    line=dict(color="#78350f", width=2)),
        text=[str(n.id) for n in truss.nodes],
        textposition="top center",
        textfont=dict(size=11, color="#fef3c7"),
        hovertemplate=("<b>Node %{text}</b><br>"
                       "deformed: (%{x:.4f}, %{y:.4f}) m<extra></extra>"),
        showlegend=False,
    ))

    fig.update_layout(
        template="plotly_dark",
        height=620,
        margin=dict(l=20, r=20, t=40, b=20),
        title=dict(text=f"Deformed shape (scale ×{scale:g})",
                   font=dict(size=14, color="#e2e8f0")),
        xaxis=dict(title="x (m)", scaleanchor="y", scaleratio=1,
                   gridcolor="#1f2937"),
        yaxis=dict(title="y (m)", gridcolor="#1f2937"),
        plot_bgcolor="#0b1220",
        paper_bgcolor="#0b1220",
    )
    return fig
