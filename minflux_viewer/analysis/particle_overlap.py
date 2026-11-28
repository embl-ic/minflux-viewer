"""
minflux_viewer.analysis.particle_overlap
=========================================
Which collected particles share **observations**: the same localizations of the
same acquisition.

Two crops that share localizations count them twice when pooled, and they are
not independent evidence (a bootstrap or a split into halves must keep them
together). A display name cannot decide this, so the check uses each particle's
recorded identity (:func:`minflux_viewer.core.particle_extract.source_identity`
and ``ParticleData.source_row``):

* **comparable rows** -- same raw-data fingerprint, row view and row count:
  shared observations are shared source rows. Exact, and identical coordinates
  on different rows stay distinct observations (multiplicity is preserved);
* **different acquisitions** -- both carry an Imspector dataset id that is a
  UUID and the ids differ, or (failing that) both carry an acquisition time and
  the times differ: nothing can be shared. Older files carry an element
  reference such as ``mfxdta:4`` in place of a UUID; it repeats across files,
  so it decides nothing;
* **uncertain** -- anything else (no identity, a particle set written before
  identities were recorded, the same acquisition id with different data):
  shared observations are looked for as **candidates** by coordinates (same
  trace id and raw position, or reconstructed display position, within
  :data:`COORD_TOL_NM`). A candidate is a hint with that limitation, never a
  verified duplicate, and finding none leaves the overlap **unknown**, never
  "none".

Per particle, the strongest applicable status:

``duplicate``  the same observations as an earlier particle under a compatible
               coordinate recipe (Z scaling factor, Z scale, transform, and
               coordinates equal up to the crop's translation);
``conflict``   the same observations as another particle under a different
               recipe -- flagged, not resolved by keeping either;
``shared``     some observations also belong to other particles;
``candidate``  coordinate matches where identity cannot decide;
``unknown``    some comparison was undecidable and found no candidate;
``none``       every comparison was decisive and nothing is shared.

Overlap groups are the connected components of shared and candidate links. A
group number therefore says nothing about the comparisons that could not be
decided: each row also records them (``OverlapRow.unresolved``), so that the
statistics never treat two groups as independent without evidence.
Pure NumPy; no Qt.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Coordinate tolerance for coordinate candidates (nm). Particle sets store
#: display coordinates as float32 (~1e-5 nm at 100 nm), far below this.
COORD_TOL_NM = 1e-3
_RAW_TOL_M = COORD_TOL_NM * 1e-9

STATUS_ORDER = ("duplicate", "conflict", "shared", "candidate", "unknown", "none")


@dataclass
class OverlapRow:
    status: str = "none"
    shared_locs: int = 0
    shared_frac: float = 0.0
    overlaps: list = field(default_factory=list)        # 1-based particle numbers
    candidates: list = field(default_factory=list)      # 1-based, coordinate matches
    duplicate_of: int | None = None                     # 1-based
    conflict_with: list = field(default_factory=list)   # 1-based
    undecided: int = 0                                  # comparisons identity could not decide
    group: int = 0                                      # 1-based overlap group
    #: Source signature of this particle (0-based, within one report) and every
    #: signature a comparison with which was undecidable -- its own included when
    #: two particles of that signature cannot be compared. The status shows only
    #: the strongest finding; this keeps the undecided comparisons behind it,
    #: which is what the statistics need (:mod:`particle_stats`).
    signature: int = 0
    unresolved: list = field(default_factory=list)

    def as_table(self) -> dict:
        """Columns for the particle table (text columns are plain strings), and
        the comparison evidence behind them (``overlap_sig``,
        ``overlap_unresolved``: not shown, read by the statistics)."""
        return {"overlap": self.status,
                "shared_pct": 100.0 * self.shared_frac,
                "overlaps": " ".join(f"#{k}" for k in sorted(set(self.overlaps) | set(self.candidates))),
                "group": int(self.group),
                "overlap_sig": int(self.signature),
                "overlap_unresolved": [int(s) for s in self.unresolved]}


def _identity(p) -> dict:
    ident = (getattr(p, "meta", None) or {}).get("source_identity")
    return ident if isinstance(ident, dict) else {}


def _row_key(p):
    """Key under which two particles' source rows are comparable, or None."""
    ident = _identity(p)
    fp = str(ident.get("fingerprint") or "")
    rows = getattr(p, "source_row", None)
    if not fp or rows is None:
        return None
    view = tuple(ident.get("row_view") or ())
    return str(ident.get("fingerprint_kind") or ""), fp, view, int(ident.get("n_rows", -1))


def _uuid(text: str) -> str:
    """Canonical form of a UUID, or "" when *text* is not one."""
    import uuid

    try:
        return str(uuid.UUID(str(text)))
    except (ValueError, AttributeError, TypeError):
        return ""


def relation(a, b) -> str:
    """``"rows"``, ``"different"`` or ``"uncertain"`` for two particles."""
    ka, kb = _row_key(a), _row_key(b)
    if ka is not None and ka == kb:
        return "rows"
    ia, ib = _identity(a), _identity(b)
    da, db = _uuid(ia.get("msr_dataset_did") or ""), _uuid(ib.get("msr_dataset_did") or "")
    if da and db:
        return "different" if da != db else "uncertain"
    ta, tb = str(ia.get("acquisition_date") or ""), str(ib.get("acquisition_date") or "")
    if ta and tb and ta != tb:
        return "different"
    return "uncertain"


def _recipe(p):
    meta = getattr(p, "meta", None) or {}
    tf = meta.get("transform_4x4")
    tf = np.eye(4) if tf is None else np.asarray(tf, float).reshape(4, 4)
    return (float(meta.get("z_scaling_factor", 1.0)), float(meta.get("z_scale", 1.0)), tf)


def recipes_compatible(a, b) -> bool:
    """Same coordinate recipe: Z scaling factor, Z scale, display transform,
    and the same coordinates for the same rows up to a translation (the crop's
    re-zero). The last catches what the recorded recipe does not, e.g. another
    drift correction of the same acquisition."""
    za, sa, ta = _recipe(a)
    zb, sb, tb = _recipe(b)
    if not (np.isclose(za, zb, rtol=1e-12, atol=0.0) and np.isclose(sa, sb, rtol=1e-12, atol=0.0)
            and np.allclose(ta, tb, rtol=0.0, atol=1e-9)):
        return False
    pa_, pb_ = np.asarray(a.points, float), np.asarray(b.points, float)
    oa, ob = np.argsort(np.asarray(a.source_row)), np.argsort(np.asarray(b.source_row))
    if pa_.shape != pb_.shape:
        return False
    d = pa_[oa, :3] - pb_[ob, :3]
    if not np.all(np.isfinite(d)):
        return False
    return bool(np.allclose(d - d.mean(axis=0), 0.0, rtol=0.0, atol=COORD_TOL_NM))


def _coord_keys(p) -> np.ndarray | None:
    """(M, 4) int64 keys (trace id, quantised position) for coordinate candidates:
    the raw position (metres) when captured, else the reconstructed display
    position (points + re-zero offset). None when neither is available."""
    loc = getattr(p, "loc", None)
    if loc is not None and np.asarray(loc).ndim == 2 and np.asarray(loc).shape[1] >= 3:
        q: np.ndarray = np.round(np.asarray(loc, float)[:, :3] / _RAW_TOL_M)
        kind = 1
    else:
        pts = np.asarray(getattr(p, "points", np.empty((0, 3))), float)
        off = (getattr(p, "meta", None) or {}).get("rezero_offset")
        if pts.ndim != 2 or pts.shape[0] == 0 or off is None:
            return None
        off = np.asarray(off, float).ravel()[:3]
        if off.size < 3 or not np.all(np.isfinite(off)):
            return None
        q = np.round((pts[:, :3] + off) / COORD_TOL_NM)
        kind = 2
    if not np.all(np.isfinite(q)):
        return None
    tid = getattr(p, "tid", None)
    t = (np.asarray(tid, float).ravel() if tid is not None else np.full(q.shape[0], np.nan))
    t = np.where(np.isfinite(t), t, -1.0)
    keys = np.column_stack([np.full(q.shape[0], kind), t, q]).astype(np.int64)
    return keys


def _shared_pairs(owner: np.ndarray, keys: np.ndarray):
    """For keys (N, k) owned by particle indices *owner* (N,): per-row flag
    "key also owned by another particle", and the set of (a, b) pairs (a < b)."""
    if keys.shape[0] == 0:
        return np.zeros(0, bool), set()
    _u, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    # Distinct owners per key: count (key, owner) pairs, not rows.
    ko = np.unique(np.column_stack([inv, owner]), axis=0)           # sorted by key, owner
    n_owners = np.bincount(ko[:, 0], minlength=counts.size)
    shared_row = n_owners[inv] > 1
    pairs: set = set()
    per_key = n_owners[ko[:, 0]]
    two = ko[per_key == 2]                                          # the common case, vectorised
    if two.size:
        ab = np.unique(two[:, 1].reshape(-1, 2), axis=0)
        pairs.update((int(a), int(b)) for a, b in ab)
    many = ko[per_key > 2]
    if many.size:
        start = 0
        for end in np.r_[np.flatnonzero(np.diff(many[:, 0])) + 1, many.shape[0]]:
            owners = many[start:end, 1]
            pairs.update((int(owners[i]), int(owners[j]))
                         for i in range(owners.size) for j in range(i + 1, owners.size))
            start = end
    return shared_row, pairs


def source_overlap(particles) -> dict:
    """Overlap report for a particle pool (see the module docstring).

    Returns ``{"rows": [OverlapRow, …], "n_groups", "exclude": {index: reason}}``
    where ``exclude`` lists the verified duplicates (0-based index → reason) for
    the default average, and ``counts`` the number of particles per status."""
    parts = list(particles)
    K = len(parts)
    rows = [OverlapRow() for _ in range(K)]
    if K == 0:
        return {"rows": rows, "n_groups": 0, "exclude": {}, "counts": {}}

    # ---- verified sharing: source rows within comparable-row groups -------- #
    key_of = [_row_key(p) for p in parts]
    keys_ids = {k: n for n, k in enumerate(dict.fromkeys(k for k in key_of if k is not None))}
    owner, rkeys = [], []
    for i, (p, k) in enumerate(zip(parts, key_of)):
        if k is None:
            continue
        src = np.asarray(p.source_row, dtype=np.int64).ravel()
        owner.append(np.full(src.size, i, dtype=np.int64))
        rkeys.append(np.column_stack([np.full(src.size, keys_ids[k], dtype=np.int64), src]))
    shared_pairs: set = set()
    if rkeys:
        own = np.concatenate(owner)
        flag, shared_pairs = _shared_pairs(own, np.vstack(rkeys))
        n_shared = np.bincount(own, weights=flag.astype(float), minlength=K)
        n_total = np.bincount(own, minlength=K)
        for i in range(K):
            rows[i].shared_locs = int(n_shared[i])
            rows[i].shared_frac = float(n_shared[i] / n_total[i]) if n_total[i] else 0.0

    # ---- relations, decided once per distinct source signature ------------- #
    sigs = [(key_of[i], str(_identity(p).get("msr_dataset_did") or ""),
             str(_identity(p).get("acquisition_date") or "")) for i, p in enumerate(parts)]
    sig_id = {s: n for n, s in enumerate(dict.fromkeys(sigs))}
    sid = np.array([sig_id[s] for s in sigs], dtype=np.int64)
    rep = {n: sigs.index(s) for s, n in sig_id.items()}
    S = len(sig_id)
    undecidable = np.zeros((S, S), dtype=bool)
    for x in range(S):
        for y in range(x, S):
            u = relation(parts[rep[x]], parts[rep[y]]) == "uncertain"
            undecidable[x, y] = undecidable[y, x] = u
    per_sig = np.bincount(sid, minlength=S)
    for i in range(K):
        s = sid[i]
        rows[i].undecided = int(per_sig[undecidable[s]].sum() - (1 if undecidable[s, s] else 0))
        rows[i].signature = int(s)
        rows[i].unresolved = [int(t) for t in np.flatnonzero(undecidable[s])
                              if t != s or per_sig[s] > 1]

    # ---- coordinate candidates, only for undecidable pairs ----------------- #
    cand_pairs: set = set()
    involved = [i for i in range(K) if rows[i].undecided]
    if involved:
        ck, co = [], []
        for i in involved:
            k = _coord_keys(parts[i])
            if k is not None:
                ck.append(k)
                co.append(np.full(k.shape[0], i, dtype=np.int64))
        if ck:
            _flag, pairs = _shared_pairs(np.concatenate(co), np.vstack(ck))
            cand_pairs = {(a, b) for a, b in pairs if undecidable[sid[a], sid[b]]}

    for a, b in shared_pairs:
        rows[a].overlaps.append(b + 1)
        rows[b].overlaps.append(a + 1)
    for a, b in cand_pairs:
        rows[a].candidates.append(b + 1)
        rows[b].candidates.append(a + 1)

    # ---- verified duplicates and recipe conflicts -------------------------- #
    exclude: dict = {}
    for a, b in sorted(shared_pairs):
        ra = np.unique(np.asarray(parts[a].source_row, np.int64))
        rb = np.unique(np.asarray(parts[b].source_row, np.int64))
        if not np.array_equal(ra, rb):
            continue
        if recipes_compatible(parts[a], parts[b]):
            if rows[b].duplicate_of is None:
                first = rows[a].duplicate_of or (a + 1)
                rows[b].duplicate_of = first
                exclude[b] = f"duplicate of #{first} (same observations)"
        else:
            rows[a].conflict_with.append(b + 1)
            rows[b].conflict_with.append(a + 1)

    # ---- groups: connected components of shared + candidate links ---------- #
    parent = list(range(K))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in shared_pairs | cand_pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    labels: dict = {}
    for i in range(K):
        rows[i].group = labels.setdefault(find(i), len(labels) + 1)

    for i, r in enumerate(rows):
        if r.duplicate_of is not None:
            r.status = "duplicate"
        elif r.conflict_with:
            r.status = "conflict"
        elif r.shared_locs > 0:
            r.status = "shared"
        elif r.candidates:
            r.status = "candidate"
        elif r.undecided:
            r.status = "unknown"
        else:
            r.status = "none"
    counts = {s: sum(1 for r in rows if r.status == s) for s in STATUS_ORDER}
    return {"rows": rows, "n_groups": len(labels), "exclude": exclude, "counts": counts}


def describe(report: dict) -> str:
    """One line for the run summary / Log, e.g. ``1 duplicate excluded, 3 share
    observations (2 groups), overlap unknown for 4``; ``""`` when nothing to say."""
    c = report.get("counts") or {}
    parts = []
    if c.get("duplicate"):
        parts.append(f"{c['duplicate']} duplicate(s) excluded")
    if c.get("conflict"):
        parts.append(f"{c['conflict']} share observations under a different coordinate recipe")
    if c.get("shared"):
        parts.append(f"{c['shared']} share observations")
    if c.get("candidate"):
        parts.append(f"{c['candidate']} coordinate candidate(s)")
    if c.get("unknown"):
        parts.append(f"overlap unknown for {c['unknown']}")
    if not parts:
        return ""
    multi = sum(1 for g in {r.group for r in report["rows"]}
                if sum(1 for r in report["rows"] if r.group == g) > 1)
    return "; ".join(parts) + (f" ({multi} overlap group(s) of 2+)" if multi else "")
