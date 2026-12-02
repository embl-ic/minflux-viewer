"""Known-truth diagnostics for synthetic particle averages, independent of Qt.

Site-centroid RMS is computed after a single rigid registration of the pooled
average to the known sites. It includes localization/sampling error and is not
a per-particle registration error or a resolution measurement. Empty sites are
reported, never filled with the model. The registration fits nearest-site
squared distances, not the reported equal-weight centroid metric.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _xyz(points, name):
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError(f"{name} must be a finite (N, 3) array")
    return p


def _rigid(source, target):
    """Proper least-squares rigid map; no scaling or reflection."""
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    fix = np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)])
    r = vt.T @ fix @ u.T
    return r, b - r @ a


def site_error(points, sites, *, symmetry: int = 8) -> dict:
    """Rigidly register *points* to canonical two-ring *sites* and measure error.

    Sites are in the canonical XY ring frame. Search all three principal-axis
    choices, both axis directions and six phases in a symmetry period, then
    perform nearest-site rigid ICP. Only one common pose is removed; no radius,
    separation, per-site position or per-particle transform is fitted here.

    ``rms_nm`` is sqrt(mean(||centroid[j] - site[j]||²)) over occupied sites;
    ``occupancy`` counts pooled points, including any background assigned to a
    site. ``max_sector_share`` combines corresponding sites on the two rings.
    Missing sites and a large sector share must be considered alongside RMS.
    """
    p, s = _xyz(points, "points"), _xyz(sites, "sites")
    sym = int(symmetry)
    if sym < 2 or s.shape != (2 * sym, 3):
        raise ValueError("sites must contain two rings in matching sector order")
    out = {"available": False, "rms_nm": float("nan"), "n_points": len(p),
           "occupancy": np.zeros(len(s), np.int64),
           "centroids": np.full_like(s, np.nan), "n_occupied": 0,
           "max_sector_share": float("nan"), "transform": None}
    if len(p) < 3:
        out["reason"] = "fewer than three pooled points"
        return out
    tree = cKDTree(s)
    centre = p.mean(axis=0)
    _, frame = np.linalg.eigh((p - centre).T @ (p - centre))
    best = None
    for k in range(3):
        for sign in (-1, 1):
            z = sign * frame[:, k]
            x = frame[:, (k + 1) % 3]
            basis = np.column_stack([x, np.cross(z, x), z])
            for ph in np.linspace(0.0, 2 * np.pi / sym, 6, endpoint=False):
                c, sn = np.cos(ph), np.sin(ph)
                rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
                r = rz @ basis.T
                t = s.mean(axis=0) - r @ centre
                previous = None
                for _ in range(40):
                    moved = p @ r.T + t
                    _, labels = tree.query(moved)
                    if previous is not None and np.array_equal(labels, previous):
                        break
                    previous = labels
                    r, t = _rigid(p, s[labels])
                d, labels = tree.query(p @ r.T + t)
                loss = float(d @ d)
                if best is None or loss < best[0]:
                    best = loss, r, t, labels
    assert best is not None
    _, r, t, labels = best
    moved = p @ r.T + t
    counts = np.bincount(labels, minlength=len(s))
    occupied = counts > 0
    centroids = np.full_like(s, np.nan)
    for j in np.flatnonzero(occupied):
        centroids[j] = moved[labels == j].mean(axis=0)
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = r, t
    rms = np.sqrt(np.mean(np.sum((centroids[occupied] - s[occupied])**2, axis=1)))
    out.update(available=True, rms_nm=float(rms), occupancy=counts, centroids=centroids,
               n_occupied=int(occupied.sum()), transform=matrix,
               max_sector_share=float(counts.reshape(2, sym).sum(axis=0).max() / len(p)))
    return out


def transform_errors(matrices, centres, axes, frame_u, *, reference_transform=None,
                     symmetry: int = 8) -> list[dict]:
    """Per-particle centre, phase and undirected-axis errors against known truth.

    Matrices map each input particle to the average. ``reference_transform``
    (from :func:`site_error`) removes that average's arbitrary common pose.
    Truth centres/axes/u are expressed in the input particle coordinates.
    Phase is modulo one symmetry period; swapping the two identical rings is
    unobservable, hence the absolute normal dot product in the tilt error.
    An absent alignment returns an unavailable row, never zero errors.
    """
    centres, axes, us = (_xyz(x, name) for x, name in
                         ((centres, "centres"), (axes, "axes"), (frame_u, "frame_u")))
    if not len(matrices) == len(centres) == len(axes) == len(us):
        raise ValueError("one centre, axis and frame vector are required per transform")
    if int(symmetry) < 2:
        raise ValueError("symmetry must be at least two")
    g = np.eye(4) if reference_transform is None else _matrix(reference_transform)
    period = 360.0 / int(symmetry)
    out = []
    for matrix, centre, axis, u in zip(matrices, centres, axes, us):
        if matrix is None:
            out.append({"available": False, "centre_nm": float("nan"),
                        "phase_deg": float("nan"), "tilt_deg": float("nan")})
            continue
        if np.linalg.norm(axis) == 0 or np.linalg.norm(u) == 0:
            raise ValueError("truth frame vectors must be nonzero")
        m = g @ _matrix(matrix)
        z = m[:3, :3] @ (axis / np.linalg.norm(axis))
        x = m[:3, :3] @ (u / np.linalg.norm(u))
        phase = float(np.rad2deg(np.arctan2(x[1], x[0])))
        out.append({"available": True,
                    "centre_nm": float(np.linalg.norm(m[:3, :3] @ centre + m[:3, 3])),
                    "phase_deg": abs((phase + period / 2) % period - period / 2),
                    "tilt_deg": float(np.rad2deg(np.arccos(np.clip(abs(z[2]), 0, 1))))})
    return out


def _matrix(value):
    m = np.asarray(value, float)
    if (m.shape != (4, 4) or not np.isfinite(m).all()
            or not np.allclose(m[3], [0, 0, 0, 1])
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(m[:3, :3]), 1.0)):
        raise ValueError("transform must be a finite proper rigid 4x4 matrix")
    return m
