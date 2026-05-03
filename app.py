"""
Truss Studio — interactive 2D truss analyzer with strength-of-materials checks.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from truss.analysis import analyze_members, total_strain_energy, total_weight
from truss.core import Member, Node, Truss
from truss.materials import MATERIALS, default_material
from truss.sections import SECTIONS, default_section
from truss.solver import solve
from truss.visualization import render_geometry, render_results


# ===================================================================
#                              SETUP
# ===================================================================

st.set_page_config(
    page_title="Truss Studio",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  /* page chrome */
  .block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px;}
  header[data-testid="stHeader"] {background: transparent;}

  /* tighter, modern feel */
  h1, h2, h3, h4 {letter-spacing: -0.01em;}
  .stTabs [data-baseweb="tab-list"] {gap: 4px;}
  .stTabs [data-baseweb="tab"] {
      background: #0f172a; border-radius: 8px 8px 0 0;
      padding: 10px 18px; color: #94a3b8;
      border: 1px solid #1e293b; border-bottom: none;
  }
  .stTabs [aria-selected="true"] {
      background: #1e293b !important; color: #38bdf8 !important;
      border-color: #334155 !important;
  }

  /* metric cards */
  div[data-testid="stMetric"] {
      background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
      border: 1px solid #1e293b; border-radius: 10px;
      padding: 14px 18px;
  }
  div[data-testid="stMetricLabel"] p {color: #94a3b8 !important;}
  div[data-testid="stMetricValue"] {color: #f1f5f9 !important; font-size: 1.6rem;}

  /* hero */
  .hero {
      background: linear-gradient(135deg, #0c4a6e 0%, #1e293b 60%, #0b1220 100%);
      padding: 22px 28px; border-radius: 14px; margin-bottom: 20px;
      border: 1px solid #1e293b;
  }
  .hero h1 {margin: 0; color: #f1f5f9; font-size: 1.9rem;}
  .hero p  {margin: 6px 0 0 0; color: #94a3b8; font-size: 0.95rem;}
  .pill {display: inline-block; padding: 3px 10px; border-radius: 99px;
         background: #082f49; color: #7dd3fc; font-size: 0.75rem;
         border: 1px solid #155e75; margin-right: 6px;}

  /* status badges */
  .badge {padding: 3px 10px; border-radius: 6px; font-size: 0.78rem;
          font-weight: 600; display: inline-block;}
  .badge-ok    {background: #064e3b; color: #6ee7b7;}
  .badge-warn  {background: #713f12; color: #fde68a;}
  .badge-fail  {background: #7f1d1d; color: #fecaca;}
  .badge-zero  {background: #1e293b; color: #94a3b8;}

  /* sidebar */
  [data-testid="stSidebar"] {background: #0a0f1a;}
  [data-testid="stSidebar"] h2 {color: #38bdf8;}

  /* dataframe rounding */
  [data-testid="stDataFrame"] {border-radius: 8px; overflow: hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ===================================================================
#                          STATE INIT
# ===================================================================

EXAMPLES_DIR = Path(__file__).parent / "examples"


def _empty_truss() -> Truss:
    return Truss(name="Untitled Truss")


def _ensure_state():
    if "truss" not in st.session_state:
        st.session_state.truss = _empty_truss()
    if "scale" not in st.session_state:
        st.session_state.scale = 100.0
    if "color_by" not in st.session_state:
        st.session_state.color_by = "stress"


_ensure_state()


# ===================================================================
#                       SIDEBAR  (file I/O)
# ===================================================================

with st.sidebar:
    st.markdown("## 🏗️ Truss Studio")
    st.caption("FEA + Strength of Materials")
    st.divider()

    st.subheader("📂 Load example")
    if EXAMPLES_DIR.exists():
        examples = sorted(EXAMPLES_DIR.glob("*.json"))
        if examples:
            ex_names = ["—"] + [p.stem.replace("_", " ").title() for p in examples]
            choice = st.selectbox("Pick a preset", ex_names, key="example_pick")
            if choice != "—":
                if st.button("Load example", use_container_width=True):
                    idx = ex_names.index(choice) - 1
                    st.session_state.truss = Truss.from_path(examples[idx])
                    st.success(f"Loaded {choice}")
                    st.rerun()

    st.divider()
    st.subheader("💾 Save / Load")
    st.download_button(
        "⬇️ Download as JSON",
        data=st.session_state.truss.to_json(),
        file_name=f"{st.session_state.truss.name.replace(' ', '_')}.json",
        mime="application/json",
        use_container_width=True,
    )
    upload = st.file_uploader("⬆️ Upload JSON", type=["json"],
                              label_visibility="collapsed")
    if upload is not None:
        try:
            st.session_state.truss = Truss.from_json(upload.read().decode("utf-8"))
            st.success("Loaded uploaded truss")
        except Exception as e:
            st.error(f"Could not parse JSON: {e}")

    st.divider()
    st.subheader("🧹 Reset")
    if st.button("Clear truss", use_container_width=True):
        st.session_state.truss = _empty_truss()
        st.rerun()

    st.divider()
    st.caption("Built with NumPy + Plotly + Streamlit")


# ===================================================================
#                              HERO
# ===================================================================

truss: Truss = st.session_state.truss

st.markdown(
    f"""
    <div class="hero">
      <h1>🏗️ Truss Studio</h1>
      <p>Interactive 2D truss analysis with stiffness-method FEA, plus full
         strength-of-materials post-processing — stress, strain, factor of safety,
         Euler buckling, slenderness, strain energy.</p>
      <div style="margin-top:10px;">
        <span class="pill">Direct stiffness method</span>
        <span class="pill">σ = P/A · ε = δ/L</span>
        <span class="pill">P_cr = π²EI/(KL)²</span>
        <span class="pill">FOS = σ_y / σ</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ===================================================================
#                              TABS
# ===================================================================

tab_geo, tab_loads, tab_run, tab_results, tab_theory = st.tabs([
    "📐 Geometry",
    "⚓ Loads & Supports",
    "▶️ Run Analysis",
    "📊 Results",
    "📚 SOM Concepts",
])


# -------------------------------------------------------------------
#                           GEOMETRY TAB
# -------------------------------------------------------------------

with tab_geo:
    left, right = st.columns([0.45, 0.55])

    with left:
        st.subheader("Project")
        truss.name = st.text_input("Truss name", value=truss.name,
                                   label_visibility="collapsed")

        st.subheader("Nodes")
        st.caption("Add a row, edit (x, y) directly. Click 🗑️ to delete.")
        node_df = pd.DataFrame(
            [{"id": n.id, "x (m)": n.x, "y (m)": n.y} for n in truss.nodes]
        ) if truss.nodes else pd.DataFrame(columns=["id", "x (m)", "y (m)"])

        edited_nodes = st.data_editor(
            node_df,
            num_rows="dynamic",
            use_container_width=True,
            key="node_editor",
            column_config={
                "id": st.column_config.NumberColumn("ID", help="1-based",
                                                    disabled=True),
                "x (m)": st.column_config.NumberColumn(format="%.4f"),
                "y (m)": st.column_config.NumberColumn(format="%.4f"),
            },
        )

        # rebuild nodes preserving load/support data
        existing_by_id = {n.id: n for n in truss.nodes}
        new_nodes: list[Node] = []
        for i, row in enumerate(edited_nodes.itertuples(index=False), start=1):
            x = float(row[1] or 0.0)
            y = float(row[2] or 0.0)
            old = existing_by_id.get(i)
            new_nodes.append(Node(
                id=i, x=x, y=y,
                fx=old.fx if old else 0.0,
                fy=old.fy if old else 0.0,
                support=old.support if old else "free",
            ))
        truss.nodes = new_nodes

        st.subheader("Members")
        st.caption("Reference nodes by ID. Pick material and cross-section.")
        mat_options = list(MATERIALS.keys())
        sec_options = list(SECTIONS.keys())

        member_df = pd.DataFrame(
            [{
                "id": m.id, "start": m.start, "end": m.end,
                "material": m.material, "section": m.section,
            } for m in truss.members]
        ) if truss.members else pd.DataFrame(
            columns=["id", "start", "end", "material", "section"]
        )

        edited_members = st.data_editor(
            member_df,
            num_rows="dynamic",
            use_container_width=True,
            key="member_editor",
            column_config={
                "id": st.column_config.NumberColumn("ID", disabled=True),
                "start": st.column_config.NumberColumn("Start node",
                                                        min_value=1, step=1),
                "end": st.column_config.NumberColumn("End node",
                                                      min_value=1, step=1),
                "material": st.column_config.SelectboxColumn(
                    "Material", options=mat_options, required=True),
                "section": st.column_config.SelectboxColumn(
                    "Section", options=sec_options, required=True),
            },
        )

        new_members: list[Member] = []
        for i, row in enumerate(edited_members.itertuples(index=False), start=1):
            try:
                start = int(row[1]) if row[1] else 0
                end = int(row[2]) if row[2] else 0
                if start < 1 or end < 1 or start > len(new_nodes) or end > len(new_nodes):
                    continue
                mat = row[3] if row[3] in MATERIALS else default_material().name
                sec = row[4] if row[4] in SECTIONS else default_section().name
                new_members.append(Member(id=i, start=start, end=end,
                                          material=mat, section=sec))
            except (ValueError, TypeError):
                continue
        truss.members = new_members

        # determinacy banner
        diff, label = truss.determinacy()
        if diff < 0:
            st.error(f"⚠️ {label}  —  m + r = {len(truss.members) + len(truss.constrained_dofs())}, "
                     f"2j = {2 * truss.num_nodes}. Add members/supports.")
        elif diff == 0:
            st.success(f"✅ {label}  —  m + r = 2j = {2 * truss.num_nodes}")
        else:
            st.info(f"ℹ️ {label}  —  the stiffness method handles this fine.")

    with right:
        st.subheader("Live Preview")
        st.plotly_chart(render_geometry(truss), use_container_width=True,
                        key="geo_preview")
        st.caption("Hover any element for details. Numbers in pill badges = member IDs.")


# -------------------------------------------------------------------
#                       LOADS & SUPPORTS TAB
# -------------------------------------------------------------------

with tab_loads:
    if not truss.nodes:
        st.warning("Add nodes in the Geometry tab first.")
    else:
        left, right = st.columns([0.45, 0.55])

        with left:
            st.subheader("Supports")
            st.caption("`pin` = both DOFs fixed,  `roller-x` = free in x, fixed in y, "
                       "`roller-y` = free in y, fixed in x.")
            sup_df = pd.DataFrame(
                [{"node": n.id, "support": n.support} for n in truss.nodes]
            )
            edited_sup = st.data_editor(
                sup_df,
                use_container_width=True,
                hide_index=True,
                key="support_editor",
                column_config={
                    "node": st.column_config.NumberColumn("Node", disabled=True),
                    "support": st.column_config.SelectboxColumn(
                        "Support type",
                        options=["free", "pin", "roller-x", "roller-y"],
                        required=True),
                },
            )
            sup_map = dict(zip(edited_sup["node"], edited_sup["support"]))
            for n in truss.nodes:
                n.support = sup_map.get(n.id, "free")

            st.subheader("Loads (kN)")
            st.caption("Enter force components per node, in **kilonewtons**. "
                       "Internally converted to N.")
            load_df = pd.DataFrame(
                [{"node": n.id,
                  "Fx (kN)": n.fx / 1000,
                  "Fy (kN)": n.fy / 1000} for n in truss.nodes]
            )
            edited_load = st.data_editor(
                load_df,
                use_container_width=True,
                hide_index=True,
                key="load_editor",
                column_config={
                    "node": st.column_config.NumberColumn("Node", disabled=True),
                    "Fx (kN)": st.column_config.NumberColumn(format="%.3f"),
                    "Fy (kN)": st.column_config.NumberColumn(format="%.3f"),
                },
            )
            for _, row in edited_load.iterrows():
                n = truss.node(int(row["node"]))
                n.fx = float(row["Fx (kN)"] or 0.0) * 1000
                n.fy = float(row["Fy (kN)"] or 0.0) * 1000

        with right:
            st.subheader("Preview with loads + supports")
            st.plotly_chart(render_geometry(truss), use_container_width=True,
                            key="loads_preview")


# -------------------------------------------------------------------
#                          RUN TAB
# -------------------------------------------------------------------

with tab_run:
    st.subheader("Pre-flight")
    c1, c2, c3, c4 = st.columns(4)
    diff, label = truss.determinacy()
    c1.metric("Nodes", truss.num_nodes)
    c2.metric("Members", len(truss.members))
    c3.metric("DOFs", truss.num_dofs)
    c4.metric("Constrained DOFs", len(truss.constrained_dofs()))

    st.write(f"**Determinacy:** {label}")
    st.write(f"**Self-weight estimate:** {total_weight(truss):.1f} kg")

    can_run = (truss.num_nodes >= 2 and len(truss.members) >= 1
               and len(truss.constrained_dofs()) >= 3)
    if not can_run:
        st.warning("Need ≥2 nodes, ≥1 member, and ≥3 constrained DOFs to solve.")
    else:
        st.success("Ready to run.")

    if st.button("▶️ Run Analysis", type="primary", use_container_width=True,
                 disabled=not can_run):
        result = solve(truss)
        if result.singular:
            st.error("System is singular — the structure is a mechanism. "
                     "Check supports and member topology.")
        else:
            st.session_state.solve_result = result
            st.session_state.member_results = analyze_members(truss, result.U)
            st.success("Analysis complete. Switch to **Results**.")


# -------------------------------------------------------------------
#                         RESULTS TAB
# -------------------------------------------------------------------

with tab_results:
    res = st.session_state.get("solve_result")
    mres = st.session_state.get("member_results")

    if res is None or mres is None:
        st.info("Run an analysis first (▶️ Run Analysis tab).")
    else:
        # ---- top-line metrics
        max_disp = float(np.max(np.abs(res.U))) * 1000  # mm
        max_stress = max((abs(r.sigma) for r in mres), default=0.0) / 1e6  # MPa
        min_fos = min((r.governing_fos for r in mres), default=float("inf"))
        u_total = total_strain_energy(mres)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Max |displacement|", f"{max_disp:.3f} mm")
        c2.metric("Max |stress|", f"{max_stress:.2f} MPa")
        c3.metric("Min FOS",
                  f"{min_fos:.2f}" if min_fos != float("inf") else "∞",
                  delta="safe" if min_fos >= 1.5 else ("marginal" if min_fos >= 1 else "FAIL"),
                  delta_color="normal" if min_fos >= 1.5 else "inverse")
        c4.metric("Strain energy", f"{u_total:.2f} J")

        st.divider()

        # ---- visualization controls
        cc1, cc2 = st.columns([0.6, 0.4])
        with cc1:
            st.session_state.color_by = st.radio(
                "Color members by",
                options=["stress", "force", "fos"],
                horizontal=True,
                format_func=lambda s: {"stress": "Axial Stress σ",
                                       "force": "Axial Force P",
                                       "fos": "Factor of Safety"}[s],
            )
        with cc2:
            # auto-suggest a deformation scale: target ~5% of structure extent
            xs = np.array([n.x for n in truss.nodes])
            ys = np.array([n.y for n in truss.nodes])
            extent = max(float(np.ptp(xs)), float(np.ptp(ys)), 1.0)
            ux = res.U[0::2]
            uy = res.U[1::2]
            disp_max = max(float(np.max(np.hypot(ux, uy))), 1e-12)
            suggested = max(1.0, 0.05 * extent / disp_max)
            st.session_state.scale = st.slider(
                "Deformation scale", min_value=1.0, max_value=float(suggested * 5),
                value=float(suggested), step=1.0,
            )

        st.plotly_chart(
            render_results(truss, res.U, mres,
                           scale=st.session_state.scale,
                           color_by=st.session_state.color_by),
            use_container_width=True, key="results_plot",
        )

        # ---- tables
        st.divider()
        st.subheader("Nodal displacements")
        disp_rows = []
        for i, n in enumerate(truss.nodes):
            disp_rows.append({
                "Node": n.id,
                "Ux (mm)": res.U[2 * i] * 1000,
                "Uy (mm)": res.U[2 * i + 1] * 1000,
                "|U| (mm)": (res.U[2 * i] ** 2 + res.U[2 * i + 1] ** 2) ** 0.5 * 1000,
            })
        st.dataframe(pd.DataFrame(disp_rows).style.format({
            "Ux (mm)": "{:.4f}", "Uy (mm)": "{:.4f}", "|U| (mm)": "{:.4f}"
        }), use_container_width=True, hide_index=True)

        st.subheader("Reactions")
        react_rows = []
        for d in res.constrained_dofs:
            node = d // 2 + 1
            comp = "Rx" if d % 2 == 0 else "Ry"
            react_rows.append({
                "Node": node, "Component": comp,
                "Reaction (kN)": res.reactions_full[d] / 1000,
            })
        if react_rows:
            st.dataframe(pd.DataFrame(react_rows).style.format({
                "Reaction (kN)": "{:.3f}"
            }), use_container_width=True, hide_index=True)

        st.subheader("Member forces & SOM checks")
        member_rows = []
        for r in mres:
            member_rows.append({
                "Member": r.member_id,
                "Nodes": f"{r.start}→{r.end}",
                "L (m)": r.L,
                "Material": r.material,
                "Section": r.section,
                "P (kN)": r.P / 1000,
                "Type": "T" if r.is_tension else ("C" if r.P < 0 else "—"),
                "σ (MPa)": r.sigma / 1e6,
                "ε (‰)": r.strain * 1000,
                "λ = L/r": r.slenderness,
                "P_cr (kN)": r.p_critical / 1000 if r.p_critical else None,
                "FOS_yield": r.fos_yield if r.fos_yield != float("inf") else None,
                "FOS_buckle": r.fos_buckling,
                "FOS_min": r.governing_fos if r.governing_fos != float("inf") else None,
                "Status": r.status,
            })
        df = pd.DataFrame(member_rows)

        def _color_status(val: str) -> str:
            if "FAIL" in val:
                return "background-color: #7f1d1d; color: #fecaca; font-weight: 600;"
            if val == "Marginal":
                return "background-color: #713f12; color: #fde68a; font-weight: 600;"
            if val == "Acceptable":
                return "background-color: #1f3b25; color: #bbf7d0;"
            if val == "Safe":
                return "background-color: #064e3b; color: #6ee7b7; font-weight: 600;"
            return "color: #94a3b8;"

        styled = df.style.format({
            "L (m)": "{:.3f}", "P (kN)": "{:+.2f}", "σ (MPa)": "{:+.2f}",
            "ε (‰)": "{:+.3f}", "λ = L/r": "{:.1f}", "P_cr (kN)": "{:.2f}",
            "FOS_yield": "{:.2f}", "FOS_buckle": "{:.2f}", "FOS_min": "{:.2f}",
        }, na_rep="—").map(_color_status, subset=["Status"])
        st.dataframe(styled, use_container_width=True, hide_index=True)


# -------------------------------------------------------------------
#                       SOM CONCEPTS TAB
# -------------------------------------------------------------------

with tab_theory:
    st.subheader("Strength of Materials — applied to your truss")

    st.markdown(r"""
This tool isn't a black box. Each member result is computed from the
fundamental equations you'd see in a first-year SOM course. Here are the
ones at work:
""")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 1️⃣ Hooke's Law (axial)")
        st.latex(r"\sigma = E \, \varepsilon \quad ; \quad \varepsilon = \frac{\Delta L}{L}")
        st.markdown(
            "Stress is proportional to strain through the elastic modulus *E*. "
            "We compute Δ*L* from the FEA displacement solution by projecting "
            "the nodal motion onto the member axis."
        )

        st.markdown("#### 2️⃣ Axial stress")
        st.latex(r"\sigma = \frac{P}{A}")
        st.markdown(
            "Compares directly against the material's yield stress σ_y. "
            "The **factor of safety against yield** is FOS_y = σ_y / |σ|."
        )

        st.markdown("#### 3️⃣ Strain energy")
        st.latex(r"U = \tfrac{1}{2} P \, \Delta L = \frac{P^{2} L}{2 A E}")
        st.markdown(
            "The reported total strain energy on the Results tab is the sum "
            "over all members. By Castigliano's theorem, this equals the "
            "external work, so it should match Σ ½ F·δ at the loaded DOFs."
        )

    with col2:
        st.markdown("#### 4️⃣ Euler buckling (compression members)")
        st.latex(r"P_{cr} = \frac{\pi^{2} E I}{(K L)^{2}}")
        st.markdown(
            "Slender compression members fail by buckling **before** they yield. "
            "We use *K* = 1.0 (pinned-pinned ends — correct for an ideal truss). "
            "FOS_buckle = P_cr / |P|."
        )

        st.markdown("#### 5️⃣ Slenderness ratio")
        st.latex(r"\lambda = \frac{K L}{r} \quad ; \quad r = \sqrt{\frac{I}{A}}")
        st.markdown(
            "Tall, thin columns have high λ and low buckling capacity. "
            "Most steel codes flag λ > 200 as too slender for a primary member."
        )

        st.markdown("#### 6️⃣ Governing factor of safety")
        st.latex(r"\mathrm{FOS} = \min(\mathrm{FOS}_{yield},\, \mathrm{FOS}_{buckle})")
        st.markdown(
            "A member 'passes' only when *both* failure modes have FOS ≥ 1. "
            "Status badges in the Results table show **Safe / Acceptable / Marginal / FAIL**."
        )

    st.divider()

    st.subheader("How the FEA fits in")
    st.markdown(r"""
We use the **direct stiffness method**:

1. For each member at angle θ, the local 2-DOF axial stiffness is
   $k_{local} = AE/L \begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$.
2. Rotate to global coordinates with the transformation
   $\mathbf{T} = \begin{bmatrix} c & s & 0 & 0 \\ 0 & 0 & c & s \end{bmatrix}$,
   giving the 4×4 global element stiffness
   $\mathbf{k} = \mathbf{T}^{T} k_{local} \mathbf{T}$.
3. Assemble all member stiffnesses into the global $\mathbf{K}$ by summing
   contributions at shared DOFs.
4. Partition into free vs constrained DOFs:
   $\mathbf{K}_{ff}\mathbf{U}_{f} = \mathbf{F}_{f}$.
5. Solve for free displacements; back-out reactions
   $\mathbf{R} = \mathbf{K}_{cf}\mathbf{U}_{f} - \mathbf{F}_{c}$.
6. For each member, recover the axial elongation by projecting the nodal
   displacement onto the member axis: ΔL = [-c, -s, c, s] · u_e.
7. Apply the SOM equations above.
""")

    if st.session_state.get("member_results"):
        st.divider()
        st.subheader("Worked example from your current solution")
        mres = st.session_state.member_results
        # pick the most-stressed member for the worked example
        target = max(mres, key=lambda r: abs(r.sigma))
        st.markdown(f"**Member {target.member_id}** ({target.start} → {target.end}) "
                    f"— *{target.material}*, *{target.section}*")
        c1, c2, c3 = st.columns(3)
        c1.metric("Length L", f"{target.L:.4f} m")
        c2.metric("Area A", f"{target.A * 1e4:.2f} cm²")
        c3.metric("E", f"{target.E / 1e9:.1f} GPa")

        st.markdown("**Axial behavior:**")
        st.latex(rf"\Delta L = {target.elongation*1000:.4f}\ \text{{mm}} \;\Rightarrow\; "
                 rf"\varepsilon = \frac{{\Delta L}}{{L}} = {target.strain*1000:.4f}\,\permil")
        st.latex(rf"P = \frac{{AE}}{{L}}\Delta L = {target.P/1000:+.3f}\ \text{{kN}}")
        st.latex(rf"\sigma = \frac{{P}}{{A}} = {target.sigma/1e6:+.3f}\ \text{{MPa}}\;"
                 rf"\;(\sigma_y = {target.yield_stress/1e6:.0f}\ \text{{MPa}})")
        st.latex(rf"\mathrm{{FOS}}_{{yield}} = \frac{{\sigma_y}}{{|\sigma|}} = "
                 rf"{target.fos_yield:.2f}")
        if target.is_compression and target.p_critical:
            st.latex(rf"P_{{cr}} = \frac{{\pi^{{2}} E I}}{{L^{{2}}}} = "
                     rf"{target.p_critical/1000:.2f}\ \text{{kN}}")
            st.latex(rf"\mathrm{{FOS}}_{{buckle}} = \frac{{P_{{cr}}}}{{|P|}} = "
                     rf"{target.fos_buckling:.2f}\;\;\Rightarrow\;\; "
                     rf"\text{{Verdict: {target.status}}}")
        else:
            st.markdown(f"_Tension member — buckling not applicable._  "
                        f"**Verdict: {target.status}**")
