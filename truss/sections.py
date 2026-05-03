"""
Cross-section library. Sections expose:
  A = area (m^2)
  I = least second moment of area (m^4)  — drives Euler buckling
  r = radius of gyration = sqrt(I/A)     — drives slenderness ratio

`I` uses the *minimum* principal moment of inertia, which is the correct
quantity for buckling about the weak axis.
"""
from dataclasses import dataclass
from math import pi, sqrt


@dataclass(frozen=True)
class Section:
    name: str
    A: float   # m^2
    I: float   # m^4 (minimum)
    label: str # short tag for tables/plots

    @property
    def r(self) -> float:
        return sqrt(self.I / self.A) if self.A > 0 else 0.0


def solid_circle(diameter_mm: float) -> Section:
    d = diameter_mm / 1000.0
    A = pi * d * d / 4
    I = pi * d ** 4 / 64
    return Section(name=f"Solid Circle ø{diameter_mm:g} mm", A=A, I=I,
                   label=f"⌀{diameter_mm:g}")


def hollow_circle(outer_mm: float, thickness_mm: float) -> Section:
    do = outer_mm / 1000.0
    di = (outer_mm - 2 * thickness_mm) / 1000.0
    A = pi * (do ** 2 - di ** 2) / 4
    I = pi * (do ** 4 - di ** 4) / 64
    return Section(name=f"Hollow Circle ø{outer_mm:g}×{thickness_mm:g}t mm",
                   A=A, I=I, label=f"⌀{outer_mm:g}t{thickness_mm:g}")


def rectangle(width_mm: float, depth_mm: float) -> Section:
    b = width_mm / 1000.0
    h = depth_mm / 1000.0
    A = b * h
    # weak-axis I governs buckling
    I = min(b * h ** 3, h * b ** 3) / 12
    return Section(name=f"Rectangle {width_mm:g}×{depth_mm:g} mm", A=A, I=I,
                   label=f"R{width_mm:g}x{depth_mm:g}")


def square_tube(side_mm: float, thickness_mm: float) -> Section:
    a = side_mm / 1000.0
    t = thickness_mm / 1000.0
    inner = a - 2 * t
    A = a * a - inner * inner
    I = (a ** 4 - inner ** 4) / 12
    return Section(name=f"Square Tube {side_mm:g}×{thickness_mm:g}t mm",
                   A=A, I=I, label=f"☐{side_mm:g}t{thickness_mm:g}")


SECTIONS: dict[str, Section] = {
    s.name: s for s in [
        solid_circle(20),
        solid_circle(50),
        hollow_circle(60, 4),
        hollow_circle(100, 6),
        rectangle(50, 100),
        rectangle(75, 150),
        square_tube(80, 5),
        square_tube(120, 8),
    ]
}


def default_section() -> Section:
    return SECTIONS["Hollow Circle ø60×4t mm"]
