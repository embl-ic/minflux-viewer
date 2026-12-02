"""NPC crops made by the sample-data engine, with independent known poses.

Not collected as a test module. Molecule/trace sampling comes from the app's
simulator; only a rigid phase, crop offset and optional uniform background are
added here. Truth is captured before those additions, never inferred by a fit.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from minflux_viewer.core.simulate import npc_layout, simulate_localizations


def make_set(n=12, *, seed=31, molecules=60, precision=4.0, background=0.0,
             tilt_max=0.0, diameter=107.0, separation=50.0):
    rng = np.random.default_rng(seed)
    particles, tids, centres, axes, us = [], [], [], [], []
    sites = None
    for _ in range(n):
        params = dict(n_pores=1, diameter_nm=diameter, ring_sep_nm=separation,
                      size_nm=0.0, field_curvature=0.0, local_tilt_deg=tilt_max)
        draw = int(rng.integers(2**31))
        layout = npc_layout(params, np.random.default_rng(draw))
        c, z, u, v = layout.centres[0], layout.axes[0], layout.u[0], layout.v[0]
        if sites is None:
            sites = (layout.sites[0] - c) @ np.column_stack([u, v, z])
        p, tid, _ = simulate_localizations("npc", n_points=molecules, locs_per_trace=4.0,
                                          precision_nm=precision, params=params, seed=draw)
        phase = rng.uniform(0.0, np.pi / 4)
        spin = Rotation.from_rotvec(z * phase).as_matrix()
        centre = rng.normal(0, 5, 3)
        p = (p - c) @ spin.T + centre
        count = int(round(molecules * background))
        if count:
            bg = rng.uniform(-75, 75, (count, 3)) + centre
            bg = np.repeat(bg, 4, axis=0) + rng.normal(0, precision, (count * 4, 3))
            p = np.vstack([p, bg])
            tid = np.r_[tid, np.repeat(np.arange(count) + tid.max() + 1, 4)]
        particles.append(p)
        tids.append(tid)
        centres.append(centre)
        axes.append(z)
        us.append(spin @ u)
    return dict(particles=particles, tids=tids, sites=sites, centres=np.array(centres),
                axes=np.array(axes), frame_u=np.array(us))


def average(truth, method):
    """A fixed evaluation protocol, separate from the production defaults."""
    from minflux_viewer.analysis import npc_geomfit as gf
    from minflux_viewer.analysis import particle_average as pa

    parts = [pa.collapse_traces(p, t) for p, t in zip(truth["particles"], truth["tids"])]
    kw = dict(box_nm=180.0, pixel_nm=3.0, n_angles=72, sigma_nm=3.0, correct_tilt=True,
              tilt_axis="ring", ring_options={"tilt_max_deg": 30.0, "inter_min_nm": 30.0},
              max_shift_nm=20.0, n_workers=1)
    if method == "geomfit":
        return gf.average_npc_geomfit(parts, subunit_init=False, uncertainty=False)
    if method == "template":
        template = pa.geometry_template_image(
            "npc", {"diameter_nm": 107.0, "corner_nm": 8.0, "symmetry": 8},
            box_nm=180.0, pixel_nm=3.0)
        return pa.average_template_provided(parts, template, rotation_period_deg=45.0, **kw)
    if method == "npc_free":
        kw.update(reference_symmetry=8, rotation_period_deg=45.0)
    return pa.average_template_free(parts, n_iter=15, **kw)
