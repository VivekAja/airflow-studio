"""Model loading and placement. The wind always blows towards +x in the solver,
so a change of wind direction rotates the model (and its points) instead."""
from dataclasses import dataclass
import numpy as np
import trimesh

from .config import UNITS


def _axis(name):
    v = np.zeros(3)
    v["xyz".index(name[1])] = 1.0 if name[0] == "+" else -1.0
    return v


def transform_for(cfg, bounds):
    """4x4 matrix taking model coordinates (metres) to solver coordinates."""
    front, up = _axis(cfg.front), _axis(cfg.up)
    # align: model front -> -x, model up -> +z
    src = np.column_stack([front, up, np.cross(front, up)])
    dst_front, dst_up = np.array([-1.0, 0, 0]), np.array([0, 0, 1.0])
    dst = np.column_stack([dst_front, dst_up, np.cross(dst_front, dst_up)])
    align = np.eye(4)
    align[:3, :3] = dst @ src.T
    a = np.radians(cfg.wind_from_deg)
    yaw = np.eye(4)
    yaw[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    rot = yaw @ align
    corners = trimesh.bounds.corners(bounds)
    moved = trimesh.transform_points(corners, rot)
    lo, hi = moved.min(axis=0), moved.max(axis=0)
    shift = np.eye(4)
    shift[0, 3] = -(lo[0] + hi[0]) / 2
    shift[1, 3] = -(lo[1] + hi[1]) / 2
    if cfg.ground_clearance is not None:
        shift[2, 3] = cfg.ground_clearance - lo[2]
    return shift @ rot


@dataclass
class Model:
    mesh: trimesh.Trimesh
    matrix: np.ndarray
    warnings: list

    def to_solver(self, points):
        return trimesh.transform_points(np.atleast_2d(points), self.matrix)


def load_model(cfg):
    mesh = trimesh.load(cfg.model, force="mesh")
    if len(mesh.faces) == 0:
        raise ValueError(f"no triangles found in {cfg.model}")
    mesh.apply_scale(UNITS[cfg.units])
    warnings = []
    mesh.merge_vertices()
    if not mesh.is_watertight:
        warnings.append("model is not watertight (it has holes or bad edges); "
                        "the mesher may leak inside it or fail")
    size = mesh.extents.max()
    if not 0.05 <= size <= 100:
        warnings.append(f"longest side is {size:.3g} m; check the 'units' setting")
    matrix = transform_for(cfg, mesh.bounds)
    mesh.apply_transform(matrix)
    if mesh.bounds[0][2] < -1e-6:
        raise ValueError("model goes below the ground; set ground_clearance")
    return Model(mesh, matrix, warnings)
