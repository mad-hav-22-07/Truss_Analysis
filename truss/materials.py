"""
Material library. Each Material carries the engineering properties needed
for axial-member analysis: Young's modulus E, yield strength σ_y, density ρ.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    name: str
    E: float            # Young's modulus, Pa
    yield_stress: float # σ_y, Pa
    density: float      # kg/m^3
    color: str          # for plot legend


MATERIALS: dict[str, Material] = {
    "Structural Steel (A36)": Material(
        name="Structural Steel (A36)",
        E=200e9,
        yield_stress=250e6,
        density=7850,
        color="#5b8def",
    ),
    "High-Strength Steel": Material(
        name="High-Strength Steel",
        E=210e9,
        yield_stress=460e6,
        density=7850,
        color="#1f4ed8",
    ),
    "Aluminum 6061-T6": Material(
        name="Aluminum 6061-T6",
        E=68.9e9,
        yield_stress=276e6,
        density=2700,
        color="#9aa5b1",
    ),
    "Titanium Ti-6Al-4V": Material(
        name="Titanium Ti-6Al-4V",
        E=113.8e9,
        yield_stress=880e6,
        density=4430,
        color="#a78bfa",
    ),
    "Douglas Fir Timber": Material(
        name="Douglas Fir Timber",
        E=13e9,
        yield_stress=40e6,
        density=530,
        color="#b08968",
    ),
    "Concrete (C30/37)": Material(
        name="Concrete (C30/37)",
        E=33e9,
        yield_stress=30e6,
        density=2400,
        color="#6b7280",
    ),
}


def default_material() -> Material:
    return MATERIALS["Structural Steel (A36)"]
