"""
Direct stiffness solver for 2D pin-jointed trusses.

The element stiffness in global coordinates is:
    k_e = (E·A / L) · [[ c² ,  cs , -c² , -cs],
                       [ cs ,  s² , -cs , -s²],
                       [-c² , -cs ,  c² ,  cs],
                       [-cs , -s² ,  cs ,  s²]]
where c = cosθ, s = sinθ.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from truss.core import Truss


@dataclass
class SolveResult:
    U: np.ndarray            # full nodal displacement vector (m), length 2N
    reactions_full: np.ndarray  # full reaction vector (N), length 2N (zero on free DOFs)
    K: np.ndarray            # assembled global stiffness (N/m)
    free_dofs: np.ndarray
    constrained_dofs: np.ndarray
    singular: bool = False


def _element_k(E: float, A: float, L: float, theta: float) -> np.ndarray:
    if L == 0:
        return np.zeros((4, 4))
    c, s = cos(theta), sin(theta)
    q = np.array([
        [c * c,  c * s, -c * c, -c * s],
        [c * s,  s * s, -c * s, -s * s],
        [-c * c, -c * s,  c * c,  c * s],
        [-c * s, -s * s,  c * s,  s * s],
    ])
    return (E * A / L) * q


def assemble_global_K(truss: Truss) -> np.ndarray:
    n_dof = truss.num_dofs
    K = np.zeros((n_dof, n_dof))
    for m in truss.members:
        _, _, L, theta = truss.member_geometry(m)
        E = m.material_obj().E
        A = m.section_obj().A
        ke = _element_k(E, A, L, theta)
        n1, n2 = m.start - 1, m.end - 1
        dofs = [2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1]
        for r in range(4):
            for c in range(4):
                K[dofs[r], dofs[c]] += ke[r, c]
    return K


def solve(truss: Truss) -> SolveResult:
    n_dof = truss.num_dofs
    K = assemble_global_K(truss)
    F = np.array(truss.load_vector(), dtype=float)
    constrained = np.array(truss.constrained_dofs(), dtype=int)
    all_dofs = np.arange(n_dof)
    free = np.setdiff1d(all_dofs, constrained)

    U = np.zeros(n_dof)
    reactions_full = np.zeros(n_dof)
    singular = False

    if free.size == 0:
        # everything pinned — nothing to solve
        reactions_full = -F
        return SolveResult(U, reactions_full, K, free, constrained, singular)

    K_ff = K[np.ix_(free, free)]
    F_f = F[free]

    try:
        U_f = np.linalg.solve(K_ff, F_f)
    except np.linalg.LinAlgError:
        singular = True
        U_f = np.zeros_like(F_f)

    U[free] = U_f
    # Reactions at constrained DOFs: R = K_cf · U_f − F_c
    if constrained.size > 0:
        K_cf = K[np.ix_(constrained, free)]
        F_c = F[constrained]
        reactions_full[constrained] = K_cf @ U_f - F_c

    return SolveResult(U, reactions_full, K, free, constrained, singular)
