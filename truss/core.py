"""
Core domain: Node, Member, Truss. Pure data containers + JSON I/O.
The solver and analysis layers consume these — they don't depend on Streamlit.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from math import atan2, hypot
from pathlib import Path

from truss.materials import MATERIALS, Material, default_material
from truss.sections import SECTIONS, Section, default_section


@dataclass
class Node:
    id: int
    x: float
    y: float
    fx: float = 0.0   # external load X (N)
    fy: float = 0.0   # external load Y (N)
    support: str = "free"  # "free" | "pin" | "roller-x" | "roller-y"

    def constrained_dofs(self) -> list[int]:
        base = 2 * (self.id - 1)
        if self.support == "pin":
            return [base, base + 1]
        if self.support == "roller-x":  # roller on x-surface → restrains Y
            return [base + 1]
        if self.support == "roller-y":  # roller on y-surface → restrains X
            return [base]
        return []


@dataclass
class Member:
    id: int
    start: int   # 1-based node id
    end: int     # 1-based node id
    material: str = field(default_factory=lambda: default_material().name)
    section: str = field(default_factory=lambda: default_section().name)

    def material_obj(self) -> Material:
        return MATERIALS[self.material]

    def section_obj(self) -> Section:
        return SECTIONS[self.section]


@dataclass
class Truss:
    nodes: list[Node] = field(default_factory=list)
    members: list[Member] = field(default_factory=list)
    name: str = "Untitled Truss"

    # ---------- geometry helpers ----------
    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_dofs(self) -> int:
        return 2 * len(self.nodes)

    def node(self, nid: int) -> Node:
        return self.nodes[nid - 1]

    def member_geometry(self, m: Member) -> tuple[float, float, float, float]:
        """Returns (dx, dy, length, theta_radians)."""
        n1, n2 = self.node(m.start), self.node(m.end)
        dx, dy = n2.x - n1.x, n2.y - n1.y
        L = hypot(dx, dy)
        theta = atan2(dy, dx)
        return dx, dy, L, theta

    # ---------- DOF helpers ----------
    def constrained_dofs(self) -> list[int]:
        out: list[int] = []
        for n in self.nodes:
            out.extend(n.constrained_dofs())
        return sorted(set(out))

    def load_vector(self) -> list[float]:
        F = [0.0] * self.num_dofs
        for n in self.nodes:
            base = 2 * (n.id - 1)
            F[base] += n.fx
            F[base + 1] += n.fy
        return F

    # ---------- determinacy ----------
    def determinacy(self) -> tuple[int, str]:
        """
        2D truss check:  m + r vs 2j
          m + r  < 2j  → unstable (mechanism)
          m + r == 2j  → statically determinate
          m + r  > 2j  → statically indeterminate
        Returns (degree, label).
        """
        m = len(self.members)
        r = len(self.constrained_dofs())
        j = self.num_nodes
        diff = m + r - 2 * j
        if diff < 0:
            return diff, "Unstable (mechanism)"
        if diff == 0:
            return 0, "Statically determinate"
        return diff, f"Statically indeterminate (degree {diff})"

    # ---------- JSON I/O ----------
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "nodes": [asdict(n) for n in self.nodes],
            "members": [asdict(m) for m in self.members],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Truss":
        nodes = [Node(**n) for n in data.get("nodes", [])]
        members = [Member(**m) for m in data.get("members", [])]
        return cls(nodes=nodes, members=members, name=data.get("name", "Untitled Truss"))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Truss":
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_path(cls, path: str | Path) -> "Truss":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
