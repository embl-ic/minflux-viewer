"""Synthetic nuclear-pore particles for the particle-averaging tests.

A helper, not a test module (pytest collects only ``test_*.py``). Deterministic
for a given seed; nothing here reads real data.

Geometry: two rings of ``symmetry`` corners at radius ``diameter/2``, a common
in-plane ``phase``, on the planes ``z = ±separation/2``. Each corner is labelled
with probability ``occupancy`` (so every particle has its own random, unequal
occupancy), a labelled corner yields Poisson(``blinks``) blinks (at least one),
each blink sits ``linkage`` nm (isotropic σ) from its corner and gives
``locs_per_blink`` localizations with σ ``jitter_xy`` / ``jitter_z`` around it
under one trace id. Optional uniform background traces and a compact contaminant
blob. The pore is then tilted (axis tilt + azimuth), its Z multiplied by
``z_scale`` and moved to ``centre``.
"""

from __future__ import annotations

import numpy as np


def _tilt_matrix(tilt_deg: float, azimuth: float) -> np.ndarray:
    """Rotation taking +Z to the axis (tilt from +Z towards azimuth)."""
    t = np.deg2rad(tilt_deg)
    axis = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])     # ⊥ to the tilt direction
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def make_npc(*, diameter=100.0, separation=50.0, symmetry=8, phase=0.0, occupancy=0.7,
             blinks=3.0, locs_per_blink=4, linkage=2.0, jitter_xy=3.0, jitter_z=5.0,
             tilt_deg=0.0, azimuth=0.0, centre=(0.0, 0.0, 0.0), z_scale=1.0,
             n_background=0, background_extent=150.0, blob=None, seed=0):
    """One synthetic pore → ``(points (N, 3), tid (N,), truth)``.

    *blob*: ``dict(n_traces=, sigma=, offset=(x, y, z))`` adds a compact cluster of
    traces (a contaminant that is not a pore)."""
    rng = np.random.default_rng(seed)
    R = diameter / 2.0
    ang = phase + 2.0 * np.pi * np.arange(symmetry) / symmetry
    ring = np.column_stack([R * np.cos(ang), R * np.sin(ang), np.zeros(symmetry)])
    corners = np.vstack([ring + [0, 0, -separation / 2.0], ring + [0, 0, separation / 2.0]])
    occupied = rng.random(corners.shape[0]) < occupancy
    if not occupied.any():
        occupied[rng.integers(corners.shape[0])] = True
    pts, tids, tid = [], [], 0
    n_blinks = 0
    for c in corners[occupied]:
        for _ in range(max(1, rng.poisson(blinks))):
            site = c + rng.normal(0.0, linkage, 3)
            loc = site + np.column_stack([rng.normal(0, jitter_xy, (locs_per_blink, 2)),
                                          rng.normal(0, jitter_z, locs_per_blink)])
            pts.append(loc)
            tids.append(np.full(locs_per_blink, tid))
            tid += 1
            n_blinks += 1
    P = np.vstack(pts)
    P = (_tilt_matrix(tilt_deg, azimuth) @ P.T).T
    P[:, 2] *= z_scale
    P += np.asarray(centre, float)
    extra_p, extra_t = [], []
    for _ in range(int(n_background)):
        site = rng.uniform(-background_extent / 2, background_extent / 2, 3) + np.asarray(centre)
        extra_p.append(site + rng.normal(0, [jitter_xy, jitter_xy, jitter_z], (locs_per_blink, 3)))
        extra_t.append(np.full(locs_per_blink, tid))
        tid += 1
    if blob:
        off = np.asarray(blob.get("offset", (0.0, 0.0, 0.0)), float) + np.asarray(centre, float)
        for _ in range(int(blob.get("n_traces", 20))):
            site = off + rng.normal(0, float(blob.get("sigma", 5.0)), 3)
            extra_p.append(site + rng.normal(0, [jitter_xy, jitter_xy, jitter_z],
                                             (locs_per_blink, 3)))
            extra_t.append(np.full(locs_per_blink, tid))
            tid += 1
    if extra_p:
        P = np.vstack([P, *extra_p])
        T = np.concatenate([*tids, *extra_t])
    else:
        T = np.concatenate(tids)
    truth = dict(diameter=float(diameter), separation=float(separation), symmetry=int(symmetry),
                 phase=float(phase), tilt_deg=float(tilt_deg), azimuth=float(azimuth),
                 centre=np.asarray(centre, float), z_scale=float(z_scale),
                 occupied=occupied, n_blinks=n_blinks)
    return P, T.astype(float), truth


def make_set(k, *, seed=0, phase_random=True, tilt_max=0.0, centre_sigma=0.0, **kw):
    """*k* pores with per-particle random phase (over one period), tilt
    (uniform up to *tilt_max*, random azimuth) and centre offset (normal σ
    *centre_sigma*, XY and Z); other keywords go to :func:`make_npc`."""
    rng = np.random.default_rng(seed)
    sym = int(kw.get("symmetry", 8))
    out = []
    for i in range(k):
        phase = rng.uniform(0, 2 * np.pi / sym) if phase_random else kw.get("phase", 0.0)
        tilt = rng.uniform(0, tilt_max) if tilt_max > 0 else 0.0
        az = rng.uniform(-np.pi, np.pi)
        centre = rng.normal(0, centre_sigma, 3) if centre_sigma > 0 else np.zeros(3)
        args = {**kw, "phase": phase, "tilt_deg": tilt, "azimuth": az, "centre": centre,
                "seed": int(rng.integers(2**31))}
        out.append(make_npc(**args))
    return out
