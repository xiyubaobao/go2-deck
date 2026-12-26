"""Geometry for metre-based odometry point clouds. No device I/O."""
from dataclasses import dataclass
from math import cos, sin, isfinite

import numpy as np


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float  # radians, counterclockwise from odom +X


@dataclass(frozen=True, eq=False)
class Scan:
    total: int
    xy: np.ndarray
    pose: Pose | None
    nearest: float | None

    def layers(self):
        if self.pose is None:
            return (self.xy,)
        r = np.hypot(*self.xy.T)
        return self.xy[r >= 1.5], self.xy[(r >= .5) & (r < 1.5)], self.xy[r < .5]


def project(points, pose=None, *, z_min=.05, z_max=1.1, cell=.05):
    """Slice in odom height, then project into forward/left axes if pose is known."""
    if not (0 < cell <= 1 and isfinite(z_min) and isfinite(z_max) and z_min < z_max):
        raise ValueError("点云过滤参数无效")
    a = np.asarray(points, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("需要 N×3 点云")
    keep = np.isfinite(a).all(axis=1) & (a[:, 2] >= z_min) & (a[:, 2] <= z_max)
    xy = a[keep, :2]
    if pose is not None:
        if not all(map(isfinite, (pose.x, pose.y, pose.yaw))):
            raise ValueError("位姿无效")
        c, s = cos(pose.yaw), sin(pose.yaw)
        xy = (xy - (pose.x, pose.y)) @ np.array([[c, -s], [s, c]])
        # Preview footprint only. Calibrate before using live.
        xy = xy[(np.abs(xy[:, 0]) > .30) | (np.abs(xy[:, 1]) > .16)]
    r = np.hypot(*xy.T)
    nearest = float(r.min()) if pose is not None and len(r) else None
    # Retain the closest point of each cell, including across colour boundaries.
    order = np.argsort(r, kind="stable")
    cells = np.floor(xy[order] / cell)
    _, indices = np.unique(cells, axis=0, return_index=True)
    return Scan(len(a), xy[order[indices]], pose, nearest)
