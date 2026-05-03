# 🏗️ Truss Studio

Interactive 2D truss analysis with **direct stiffness FEA** plus a complete
**strength-of-materials** post-processing layer (axial stress, strain, factor of
safety against yield, **Euler buckling** check, slenderness ratio, strain energy).

Built with NumPy + Plotly + Streamlit. No CLI prompts — everything happens in a
clean, professional web UI.

---

## ✨ What's inside

- **Editable spreadsheet UI** for nodes, members, loads, supports — built on
  `streamlit.data_editor`. Add a row, type an `(x, y)` coordinate, done.
- **Material library**: A36 / High-strength steel, 6061-T6 aluminum, Ti-6Al-4V,
  Douglas Fir, C30/37 concrete — each with E, σ_yield, density.
- **Section library**: solid/hollow circles, rectangles, square tubes — areas
  and weak-axis I auto-computed.
- **Per-member** material and section selection (the original CLI used a single
  global E, A — now properly relaxed).
- **Stiffness-method solver** with proper free/constrained DOF partitioning,
  reaction recovery, and singularity detection.
- **SOM checks** for every member: σ vs σ_y, P_cr from Euler, slenderness λ, and
  a **governing FOS** that picks the more critical of yield vs buckling.
- **Live Plotly visualization** with hover-on-everything: undeformed ghost,
  scaled deformed shape, color-by-stress / force / FOS, line thickness ∝ |P|.
- **Determinacy check** (`m + r vs 2j`) shown live as you build.
- **JSON load/save** + four preset trusses (Warren, Pratt, Howe, cantilever).
- **Theory tab** with the full derivation of every formula, plus a
  worked-example panel that shows the most-stressed member with all numbers
  substituted in.

---

## 🚀 Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. Pick a preset from the sidebar to see
a working analysis in two clicks.

---

## 🔬 The math (short version)

**Element stiffness in global coordinates** for a 2D truss member at angle θ:

$$
\mathbf{k}_e = \frac{EA}{L}
\begin{bmatrix}
 c^2 &  cs & -c^2 & -cs \\
 cs  &  s^2 & -cs & -s^2 \\
-c^2 & -cs &  c^2 &  cs \\
-cs  & -s^2 &  cs &  s^2
\end{bmatrix},\quad c=\cos\theta,\ s=\sin\theta
$$

**System solve** after partitioning by free / constrained DOFs:

$$
\mathbf{K}_{ff}\,\mathbf{U}_f = \mathbf{F}_f, \qquad
\mathbf{R} = \mathbf{K}_{cf}\,\mathbf{U}_f - \mathbf{F}_c
$$

**Per-member SOM**:

| Quantity | Formula |
|---|---|
| Elongation | ΔL = [-c, -s, c, s] · u_e |
| Axial force | P = (AE/L) · ΔL |
| Stress | σ = P / A |
| Strain | ε = ΔL / L |
| Strain energy | U = ½ P ΔL |
| FOS (yield) | σ_y / \|σ\| |
| Slenderness | λ = KL / r,  r = √(I/A) |
| Buckling load | P_cr = π²EI / (KL)²  (compression only) |
| FOS (buckling) | P_cr / \|P\| |

K = 1.0 (pinned-pinned) — the correct effective-length factor for an idealized
pin-jointed truss member.

---

## 📁 Project structure

```
Truss_Analysis/
├── app.py                  # Streamlit entry point
├── truss/
│   ├── __init__.py
│   ├── core.py             # Node, Member, Truss + JSON I/O
│   ├── materials.py        # Material library
│   ├── sections.py         # Cross-section library
│   ├── solver.py           # Direct stiffness solver
│   ├── analysis.py         # SOM post-processing per member
│   └── visualization.py    # Plotly figure builders
├── examples/
│   ├── warren_truss.json
│   ├── pratt_truss.json
│   ├── howe_truss.json
│   └── simple_cantilever.json
├── legacy_cli.py           # Original CLI version (preserved)
├── requirements.txt
└── README.md
```

The `truss/` package is **pure Python + NumPy** — no Streamlit dependency.
The UI sits on top of the same library you'd import into a Jupyter notebook.

---

## 🧪 Verify against textbook problems

The example trusses are good sanity checks against any standard text
(Hibbeler, Kassimali). For a Warren truss with symmetric loading, top-chord
members should come out in compression and bottom-chord members in tension —
exactly what the color-by-force view shows.

---

## 🔮 Roadmap

- [ ] Cross-section sizing optimizer (`scipy.optimize` SLSQP, minimize weight
      subject to FOS ≥ 1.5 on every member)
- [ ] Self-weight as automatic distributed load
- [ ] 3D truss extension (6 DOF per element)
- [ ] Frame elements (bending — adds rotational DOFs)
- [ ] Modal analysis: natural frequencies via det(K − ω²M) = 0
- [ ] PDF report export
