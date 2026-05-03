"""
Strength-of-Materials post-processing for each member.

Given the FEA displacement solution, this computes per-member:
  • Axial force          P  = (AE/L) · (T·u)              [Newton]
  • Axial stress         σ  = P / A                       [Pa]
  • Strain               ε  = ΔL / L = σ / E
  • Strain energy        U  = ½ · P · ΔL                  [J]
  • Yield FOS            FOS_y = σ_y / |σ|
  • Slenderness ratio    λ  = L / r
  • Euler buckling load  P_cr = π² E I / (KL)²            (compression only)
  • Buckling FOS         FOS_b = P_cr / |P|               (compression only)
  • Governing FOS        min(FOS_y, FOS_b if compression else ∞)

Effective length factor K is taken as 1.0 (pinned-pinned), which is the
correct assumption for an idealized pin-jointed truss member.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np

from truss.core import Member, Truss


EFFECTIVE_LENGTH_K = 1.0  # pinned-pinned ends


@dataclass
class MemberResult:
    member_id: int
    start: int
    end: int
    L: float
    theta_deg: float
    A: float
    I: float
    E: float
    yield_stress: float
    material: str
    section: str

    P: float          # axial force, N (+tension, -compression)
    sigma: float      # axial stress, Pa
    strain: float
    elongation: float
    strain_energy: float

    fos_yield: float
    slenderness: float
    p_critical: float | None   # None for tension members
    fos_buckling: float | None
    governing_fos: float
    status: str       # human-readable verdict

    @property
    def is_tension(self) -> bool:
        return self.P >= 0

    @property
    def is_compression(self) -> bool:
        return self.P < 0


def _verdict(fos: float, member: "MemberResult") -> str:
    if abs(member.P) < 1e-6:
        return "Zero-force member"
    if fos == float("inf"):
        return "Safe"
    if fos < 1.0:
        # determine which mode failed
        if member.is_compression and member.fos_buckling is not None and member.fos_buckling < member.fos_yield:
            return "FAIL — buckles"
        return "FAIL — yields"
    if fos < 1.5:
        return "Marginal"
    if fos < 2.5:
        return "Acceptable"
    return "Safe"


def analyze_members(truss: Truss, U: np.ndarray) -> list[MemberResult]:
    results: list[MemberResult] = []
    for m in truss.members:
        _, _, L, theta = truss.member_geometry(m)
        mat = m.material_obj()
        sec = m.section_obj()
        E, A, I = mat.E, sec.A, sec.I
        sy = mat.yield_stress

        if L < 1e-12 or A < 1e-15:
            results.append(MemberResult(
                member_id=m.id, start=m.start, end=m.end, L=L,
                theta_deg=0.0, A=A, I=I, E=E, yield_stress=sy,
                material=m.material, section=m.section,
                P=0.0, sigma=0.0, strain=0.0, elongation=0.0, strain_energy=0.0,
                fos_yield=float("inf"), slenderness=0.0, p_critical=None,
                fos_buckling=None, governing_fos=float("inf"), status="Degenerate",
            ))
            continue

        c, s = cos(theta), sin(theta)
        n1, n2 = m.start - 1, m.end - 1
        u_e = np.array([U[2 * n1], U[2 * n1 + 1], U[2 * n2], U[2 * n2 + 1]])
        T = np.array([-c, -s, c, s])
        elongation = float(T @ u_e)
        P = (A * E / L) * elongation
        sigma = P / A
        strain = elongation / L
        strain_energy = 0.5 * P * elongation

        fos_y = sy / abs(sigma) if abs(sigma) > 1e-9 else float("inf")
        slenderness = L / sec.r if sec.r > 0 else float("inf")

        p_cr: float | None = None
        fos_b: float | None = None
        if P < 0:  # compression
            p_cr = pi ** 2 * E * I / (EFFECTIVE_LENGTH_K * L) ** 2
            fos_b = p_cr / abs(P) if abs(P) > 1e-9 else float("inf")
            governing = min(fos_y, fos_b)
        else:
            governing = fos_y

        result = MemberResult(
            member_id=m.id, start=m.start, end=m.end, L=L,
            theta_deg=float(np.degrees(theta)),
            A=A, I=I, E=E, yield_stress=sy,
            material=m.material, section=m.section,
            P=P, sigma=sigma, strain=strain,
            elongation=elongation, strain_energy=strain_energy,
            fos_yield=fos_y, slenderness=slenderness,
            p_critical=p_cr, fos_buckling=fos_b,
            governing_fos=governing, status="",
        )
        result.status = _verdict(governing, result)
        results.append(result)
    return results


def total_weight(truss: Truss) -> float:
    """Self-weight of all members (kg)."""
    total = 0.0
    for m in truss.members:
        _, _, L, _ = truss.member_geometry(m)
        total += L * m.section_obj().A * m.material_obj().density
    return total


def total_strain_energy(results: list[MemberResult]) -> float:
    return sum(r.strain_energy for r in results)
