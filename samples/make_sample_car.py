"""Build a simple sedan-like test model with a hollow engine bay.
Nose points to -x, z is up, metres, underbody at z = 0. No wheels."""
from pathlib import Path
import numpy as np
import trimesh

W = 0.9  # half width
SIDE = [(0, 0), (1.45, 0), (1.45, 0.82), (1.25, 0.82), (0, 0.67)]  # flush with the hood top


def prism(profile, y0=-W, y1=W):
    """Convex solid from an (x, z) outline pulled from y0 to y1."""
    pts = [(x, y, z) for x, z in profile for y in (y0, y1)]
    return trimesh.convex.convex_hull(np.array(pts, dtype=float))


def box(x0, x1, z0, z1, y0=-W, y1=W):
    return prism([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], y0, y1)


def build():
    parts = [
        # cabin and boot
        prism([(1.40, 0), (4.20, 0), (4.40, 0.15), (4.40, 0.70), (3.95, 0.90),
               (3.15, 1.25), (2.05, 1.25), (1.40, 0.85)]),
        # engine bay side walls
        prism(SIDE, -W, -W + 0.1),
        prism(SIDE, W - 0.1, W),
        # hood, with a vent gap at the windscreen end
        prism([(0, 0.55), (1.25, 0.70), (1.25, 0.82), (0, 0.67)]),
        # front bumper bars with two grille openings between them
        box(0, 0.14, 0.00, 0.11),
        box(0, 0.14, 0.24, 0.36),
        box(0, 0.14, 0.49, 0.62),
        # semi-open undertray
        box(0.10, 0.48, 0.00, 0.09),
        box(0.72, 1.12, 0.00, 0.09),
        # engine block
        box(0.50, 1.10, 0.16, 0.45, -0.35, 0.35),
    ]
    return trimesh.boolean.union(parts, engine="manifold")


if __name__ == "__main__":
    out = Path(__file__).with_name("simple_car.stl")
    car = build()
    car.export(out)
    print(out, "watertight:", car.is_watertight, "triangles:", len(car.faces), "size:", car.extents.round(2))
