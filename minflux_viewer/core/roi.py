"""
Shared ROI model and store.

This module keeps ROI state independent from any one viewer window.  Windows
attach lightweight canvas adapters that render and edit the records.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QPainterPath

ROI_TYPES = {
    "rectangle", "oval", "polygon", "freehand", "line", "point", "points", "angle",
    "polyline", "freehand_line", "magnetic_lasso",
    # Several pieces and/or holes — the result of ImageJ-style shape operations
    # (Shift adds a drawn shape, Alt removes it); see core/roi_logic.py.
    "composite",
    # Volume (3-D) shapes. Listed literally rather than imported from
    # roi_selection.VOLUME_ROI_TYPES to keep this module free of that import;
    # tests/test_roi_volume.py asserts the two agree.
    "cuboid", "sphere", "polyhedron", "cylinder",
}

#: A ``points`` record is ImageJ's **multi-point**: one ROI holding N markers,
#: so a set of picks is added, named, saved, selected and deleted as one entry
#: instead of N. Its geometry uses the same ``{"points": [[x, y, z], ...]}`` key
#: as the vertex types, and each marker carries a full 3-D coordinate.
MULTI_POINT_TYPES = {"points"}

#: Drawing-tool names accepted by ``set_tool``. Superset of ``ROI_TYPES`` with the
#: variant tools that produce an existing record type (a rotated rectangle is a
#: ``rectangle`` record + ``geometry["variant"]``; an ellipse is a rotated ``oval``),
#: so they are valid *tools* but never record *types*.
#: ``magic_wand`` is a TOOL only, like the rotated variants: one click grows a
#: region and files it as an ordinary ``polygon`` record (holes included, via the
#: even-odd rule), so every consumer -- masks, crop, channels, save, ImageJ
#: export -- needs no knowledge of it.
ROI_TOOLS = ROI_TYPES | {"rotated_rectangle", "ellipse", "multi_point", "magic_wand"}

#: Open multi-vertex curve types (no enclosed area; drawn as open polylines).
OPEN_LINE_TYPES = {"polyline", "freehand_line"}


@dataclass
class RoiRecord:
    id: str
    name: str
    type: str
    geometry: dict[str, Any]
    coordinate_space: str = "plot"
    target_hint: str = ""
    stroke_color: str = "#ffff00"
    line_width: float = 1.5
    visible: bool = True
    label_visible: bool = True
    source_view: str = ""
    context: dict[str, Any] = field(default_factory=dict)
    mask_key: str = ""
    selected_count: int | None = None
    selection_dirty: bool = True

    @classmethod
    def create(
        cls,
        roi_type: str,
        geometry: dict[str, Any],
        *,
        name: str | None = None,
        coordinate_space: str = "plot",
        target_hint: str = "",
        stroke_color: str = "#ffff00",
        line_width: float = 1.5,
        context: dict[str, Any] | None = None,
    ) -> RoiRecord:
        roi_id = uuid.uuid4().hex
        # Leave the name empty for auto-named ROIs; RoiStore.add assigns a
        # human-friendly 1-based name (e.g. "rectangle-1") when the ROI is stored.
        # ``context`` is accepted at creation so the drawing view can stamp its
        # scope (source_view + dataset_idx) on the ROI immediately: a line, point
        # or angle never runs a selection pass, so waiting for one would leave
        # those types permanently unscoped -- see ``core/roi_scope.py``.
        return cls(
            id=roi_id,
            name=name or "",
            type=roi_type,
            geometry=geometry,
            coordinate_space=coordinate_space,
            target_hint=target_hint,
            stroke_color=stroke_color,
            line_width=line_width,
            context=dict(context) if context else {},
        )


class RoiStore(QObject):
    changed = pyqtSignal()
    selection_changed = pyqtSignal()
    #: "Redraw the displayed ROIs from the stored records" — see restore_view_edits.
    restore_requested = pyqtSignal()
    tool_changed = pyqtSignal(str)
    active_adapter_changed = pyqtSignal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.records: list[RoiRecord] = []
        self.selected_ids: list[str] = []
        self.active_tool: str | None = None
        self.show_all: bool = False
        self.show_labels: bool = False
        self.active_adapter = None

    def set_active_adapter(self, adapter) -> None:
        if adapter is self.active_adapter:
            return
        self.active_adapter = adapter
        self.active_adapter_changed.emit(adapter)
        self.changed.emit()

    def set_tool(self, tool: str | None) -> None:
        if tool is not None and tool not in ROI_TOOLS:
            return
        self.active_tool = tool
        self.tool_changed.emit(tool or "")

    def next_type_index(self, roi_type: str) -> int:
        """Next 1-based index for naming a ROI of *roi_type* (``rectangle-1`` …),
        one past the highest existing ``<type>-<n>`` so names don't collide even
        after deletions."""
        prefix = f"{roi_type}-"
        max_n = 0
        for r in self.records:
            if r.type == roi_type and (r.name or "").startswith(prefix):
                suffix = r.name[len(prefix):]
                if suffix.isdigit():
                    max_n = max(max_n, int(suffix))
        return max_n + 1

    def _is_auto_name(self, record: RoiRecord) -> bool:
        name = record.name or ""
        if not name:
            return True
        # legacy auto name was "<type>-<4 hex chars>"
        prefix = f"{record.type}-"
        suffix = name[len(prefix):] if name.startswith(prefix) else ""
        return len(suffix) == 4 and all(c in "0123456789abcdef" for c in suffix)

    @property
    def registry(self):
        """The dataset registry ROI scopes are keyed in (the owning AppState)."""
        parent = self.parent()
        if hasattr(parent, "key_at") and hasattr(parent, "index_of"):
            return parent
        return None

    def _bind(self, record: RoiRecord) -> None:
        """Hold the record's dataset scope by key while it is in the store."""
        registry = self.registry
        if registry is not None and isinstance(getattr(record, "context", None), dict):
            from .roi_scope import bind_scope
            record.context = bind_scope(record.context, registry)

    def add(self, record: RoiRecord) -> None:
        self._bind(record)
        if self._is_auto_name(record):
            record.name = f"{record.type}-{self.next_type_index(record.type)}"
        self.records.append(record)
        self.selected_ids = [record.id]
        self.changed.emit()
        self.selection_changed.emit()

    def update(self, roi_id: str, record: RoiRecord) -> None:
        for idx, old in enumerate(self.records):
            if old.id == roi_id:
                self._bind(record)
                record.id = roi_id
                if not record.name:
                    record.name = old.name
                self.records[idx] = record
                self.changed.emit()
                return

    def delete_selected(self) -> None:
        ids = set(self.selected_ids)
        self.records = [r for r in self.records if r.id not in ids]
        self.selected_ids = []
        self.changed.emit()
        self.selection_changed.emit()

    def restore_view_edits(self) -> None:
        """Ask every view to redraw its displayed ROIs from the **stored** records,
        discarding uncommitted moves / reshapes.

        A ROI shown in a view is a live-edit *copy* of its record (ImageJ's
        ``RoiManager.restore`` puts a ``roi.clone()`` on the image), and only
        *Update* writes an edited copy back. So whenever the user acts on the list
        the stored geometry is authoritative again — selecting another entry, or
        clicking the selected entry a second time, restores it. Selection-only:
        emits neither `changed` nor `selection_changed`."""
        self.restore_requested.emit()

    def deselect(self) -> None:
        # Selection-only change → emit *only* selection_changed. Emitting `changed`
        # too would make the ROI Manager rebuild its whole list, which resets the
        # current item and breaks arrow-key navigation through the ROIs.
        self.restore_view_edits()
        self.selected_ids = []
        self.selection_changed.emit()

    def select(self, ids: list[str]) -> None:
        valid = {r.id for r in self.records}
        # Acting on the list makes the stored geometry authoritative again, so any
        # uncommitted view edit is dropped before the new selection is drawn.
        self.restore_view_edits()
        self.selected_ids = [i for i in ids if i in valid]
        self.selection_changed.emit()      # not `changed` — see deselect()

    def rename(self, roi_id: str, name: str) -> None:
        for record in self.records:
            if record.id == roi_id:
                record.name = name
                self.changed.emit()
                return

    def move_selected(self, direction: int) -> None:
        if not self.selected_ids:
            return
        selected = set(self.selected_ids)
        rng = range(1, len(self.records)) if direction < 0 else range(len(self.records) - 2, -1, -1)
        for i in rng:
            j = i + direction
            if self.records[i].id in selected and self.records[j].id not in selected:
                self.records[i], self.records[j] = self.records[j], self.records[i]
        self.changed.emit()

    def set_show_all(self, checked: bool) -> None:
        self.show_all = checked
        self.changed.emit()

    def set_show_labels(self, checked: bool) -> None:
        self.show_labels = checked
        for record in self.records:
            record.label_visible = checked
        self.changed.emit()

    def selected_records(self) -> list[RoiRecord]:
        ids = set(self.selected_ids)
        return [r for r in self.records if r.id in ids]

    def combine_selected(self) -> None:
        selected = self.selected_records()
        if len(selected) < 2:
            return
        combined = QPainterPath()
        for record in selected:
            combined = combined.united(record_to_path(record))
        polygon = combined.toFillPolygon()
        points = [[float(p.x()), float(p.y())] for p in polygon]
        if len(points) < 3:
            return
        base = selected[0]
        record = RoiRecord.create(
            "polygon",
            {"points": points, "closed": True},
            name="Combined",
            coordinate_space=base.coordinate_space,
            target_hint=base.target_hint,
            stroke_color=base.stroke_color,
            line_width=base.line_width,
        )
        self.add(record)

    def save(self, path: str | Path, records: list[RoiRecord] | None = None) -> None:
        path = Path(path)
        records = records or self.records
        if path.suffix.lower() == ".json":
            payload = {"version": 1, "rois": [self._portable(r) for r in records]}
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return
        from roifile import roiwrite
        if path.suffix.lower() == ".roi" and len(records) != 1:
            raise ValueError("ImageJ .roi export requires exactly one ROI; use .zip for ROI sets.")
        rois = [record_to_imagej(r) for r in records]
        roiwrite(str(path), rois[0] if path.suffix.lower() == ".roi" and len(rois) == 1 else rois, mode="w")

    def _portable(self, record: RoiRecord) -> dict:
        """*record* as written to a file: its dataset scope as positions."""
        payload = asdict(record)
        registry = self.registry
        if registry is not None:
            from .roi_scope import portable_scope
            payload["context"] = portable_scope(record.context, registry)
        return payload

    def load(self, path: str | Path, *, content: str | None = None) -> list[RoiRecord]:
        """Add the ROIs of a native ``.json`` set or an ImageJ ``.roi`` / ``.zip``.

        *content*: the content kind the caller already opened the file by (a
        rescue after the name's reader failed, see ``core.open_resolution``);
        it decides the reader, so a ROI set named ``.zip`` that is JSON text
        is not given to the ImageJ reader a second time.
        """
        path = Path(path)
        kind = path.suffix.lower()
        from .open_resolution import contradicting_kind

        if content is None:
            content = contradicting_kind(path)
        if content is not None or kind not in (".json", ".roi", ".zip"):
            # Opened by its content (``core.open_resolution``): the name does
            # not say which of the three it is -- or says the wrong one, a
            # RoiSet zip named ``.json`` -- and roifile decides by name.
            if content is None:
                from .format_sniff import sniff_format

                content = sniff_format(path)
            kind = {"json": ".json", "roi": ".roi", "roi_zip": ".zip"}.get(content or "", kind)
        if kind == ".json":
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            records = [roi_record_from_dict(item)
                       for item in payload.get("rois", [])]
        elif kind == ".zip" and path.suffix.lower() != ".zip":
            import zipfile

            from roifile import ImagejRoi
            with zipfile.ZipFile(path) as archive:
                members = [ImagejRoi.frombytes(archive.read(name))
                           for name in archive.namelist() if not name.endswith("/")]
            records = [record_from_imagej(roi) for roi in members]
        else:
            from roifile import roiread
            loaded = roiread(str(path))
            if not isinstance(loaded, list):
                loaded = [loaded]
            records = [record_from_imagej(roi) for roi in loaded]
        for record in records:
            self.add(record)
        return records


def record_to_path(record: RoiRecord) -> QPainterPath:
    # Areas — rotation and composite rings included — come from the one area
    # builder the shape operations use, so a Combine of rotated shapes is right.
    if record.type in {"rectangle", "oval", "polygon", "freehand", "composite"}:
        from .roi_logic import area_path
        return area_path(record)
    path = QPainterPath()
    g = record.geometry
    if record.type in {"rectangle", "oval"}:
        x, y, w, h = _bounds(g)
        if record.type == "oval":
            path.addEllipse(float(x), float(y), float(w), float(h))
        else:
            path.addRect(float(x), float(y), float(w), float(h))
    elif record.type == "line":
        pts = g.get("points", [])
        if len(pts) >= 2:
            path.moveTo(float(pts[0][0]), float(pts[0][1]))
            path.lineTo(float(pts[1][0]), float(pts[1][1]))
    elif record.type == "point":
        pt = g.get("point", [0.0, 0.0])
        x, y = float(pt[0]), float(pt[1])
        path.addEllipse(x - 2.0, y - 2.0, 4.0, 4.0)
    else:
        pts = g.get("points", [])          # vertices may carry a 3rd (depth) coord
        if pts:
            path.moveTo(float(pts[0][0]), float(pts[0][1]))
            for p in pts[1:]:
                path.lineTo(float(p[0]), float(p[1]))
            if g.get("closed", record.type in {"polygon", "freehand"}):
                path.closeSubpath()
    return path


def record_to_points(record: RoiRecord) -> np.ndarray:
    g = record.geometry
    if record.type in {"rectangle", "oval"}:
        x, y, w, h = _bounds(g)
        if record.type == "oval":
            theta = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
            return np.column_stack([x + w / 2.0 + np.cos(theta) * w / 2.0, y + h / 2.0 + np.sin(theta) * h / 2.0])
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)
    if record.type == "point":
        # A point may carry a third (depth) coordinate; ImageJ/2-D paths use x,y.
        pt = g.get("point", [0.0, 0.0])
        return np.asarray([[float(pt[0]), float(pt[1])]], dtype=float)
    raw = g.get("points", [])
    if not len(raw) and record.type == "composite":
        raw = [p for ring in g.get("rings", []) for p in ring]
    if not len(raw):
        return np.empty((0, 2), dtype=float)
    # Take (x, y) per vertex — robust to a mix of 2-D / 3-D points (drops depth).
    return np.array([[float(p[0]), float(p[1])] for p in raw], dtype=float)


def _rotated_outline_points(record: RoiRecord) -> np.ndarray:
    """Rotated outline vertices of a rectangle/oval (so a rotated box/ellipse can
    be exported to ImageJ as a polygon rather than an axis-aligned bbox)."""
    x, y, w, h = _bounds(record.geometry)
    angle = float((record.geometry or {}).get("angle", 0.0) or 0.0)
    cx, cy = x + w / 2.0, y + h / 2.0
    th = np.deg2rad(angle)
    cos_t, sin_t = np.cos(th), np.sin(th)
    if record.type == "oval":
        a = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        local = np.column_stack([(w / 2.0) * np.cos(a), (h / 2.0) * np.sin(a)])
    else:
        local = np.array([[-w / 2.0, -h / 2.0], [w / 2.0, -h / 2.0],
                          [w / 2.0, h / 2.0], [-w / 2.0, h / 2.0]])
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    return (local @ rot.T) + np.array([cx, cy])


def record_to_imagej(record: RoiRecord):
    """Convert a record to an ImageJ ROI.

    Plot/attribute-coordinate ROIs are exported by writing their (nm) geometry
    **directly as ImageJ pixel coordinates** — the spatial calibration is not
    preserved, but the shape/region is (matching a 1 nm/pixel viewer TIFF export).
    A rotated rectangle/oval is written as a polygon so the rotation survives.
    """
    from roifile import ROI_TYPE, ImagejRoi

    # ⚠ ImageJ has no volume ROI, and no projection of one is the ROI. Refusing
    # by name is the honest answer: silently writing an XY silhouette would put
    # a flat rectangle in the file under the name of a cuboid, and nothing
    # downstream could tell the difference.
    if record.type in {"cuboid", "sphere", "polyhedron", "cylinder"}:
        raise ValueError(
            f"{record.name or record.type!r} is a 3-D ROI ({record.type}); ImageJ "
            "has no volume ROI type. Save it to the native ROI-set JSON instead, "
            "which round-trips it exactly."
        )

    g = record.geometry or {}
    if record.type == "composite":
        # ImageJ's composite ("shape") ROI: a RECT carrying a MOVETO/LINETO/CLOSE
        # path in absolute coordinates (RoiDecoder.getShapeRoi).
        from .roi_logic import imagej_path
        x, y, w, h = _bounds(g)
        path = imagej_path(record)
        return ImagejRoi(roitype=ROI_TYPE.RECT, left=int(np.floor(x)), top=int(np.floor(y)),
                         right=int(np.ceil(x + w)), bottom=int(np.ceil(y + h)),
                         shape_roi_size=int(path.size), multi_coordinates=path,
                         name=record.name)
    rotated = abs(float(g.get("angle", 0.0) or 0.0)) > 1e-9
    if record.type == "rectangle" and not rotated:
        x, y, w, h = _bounds(g)
        return ImagejRoi(roitype=ROI_TYPE.RECT, left=int(round(x)), top=int(round(y)), right=int(round(x + w)), bottom=int(round(y + h)), name=record.name)
    if record.type == "oval" and not rotated:
        x, y, w, h = _bounds(g)
        return ImagejRoi(roitype=ROI_TYPE.OVAL, left=int(round(x)), top=int(round(y)), right=int(round(x + w)), bottom=int(round(y + h)), name=record.name)
    if record.type == "line":
        points = record_to_points(record)
        if points.shape[0] >= 2:
            x1, y1 = points[0]
            x2, y2 = points[1]
            return ImagejRoi(
                roitype=ROI_TYPE.LINE,
                left=int(round(min(x1, x2))), top=int(round(min(y1, y2))),
                right=int(round(max(x1, x2))), bottom=int(round(max(y1, y2))),
                x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                name=record.name,
            )
    if rotated and record.type in {"rectangle", "oval"}:
        points = _rotated_outline_points(record)
        export_type = "polygon"
    else:
        points = record_to_points(record)
        export_type = record.type
    roi = ImagejRoi.frompoints(np.asarray(points, dtype=float), name=record.name)
    mapping = {
        "polygon": ROI_TYPE.POLYGON,
        "freehand": ROI_TYPE.FREEHAND,
        "point": ROI_TYPE.POINT,
        # ImageJ's POINT already holds N coordinates, so a multi-point ROI
        # round-trips exactly rather than being flattened to one marker.
        "points": ROI_TYPE.POINT,
        "polyline": ROI_TYPE.POLYLINE,
        "freehand_line": ROI_TYPE.FREELINE,
        "magnetic_lasso": ROI_TYPE.POLYLINE,
        "angle": ROI_TYPE.POLYLINE,
    }
    roi.roitype = mapping.get(export_type, ROI_TYPE.POLYGON)
    return roi


def roi_record_from_dict(payload: dict) -> RoiRecord:
    """Build a :class:`RoiRecord` from a saved dict, ignoring keys it lacks.

    ``RoiRecord(**payload)`` raises ``TypeError`` on any extra key, which turned
    a forward-compatible field into a hard failure with an error message about
    ``__init__`` that says nothing about the file. Saved sets legitimately carry
    extras — ``dataset_id`` is written per member of a Zarr project — and a set
    written by a newer version will carry more. Unknown keys are dropped and
    **named** in the returned record's context, so nothing is lost silently.
    """
    from dataclasses import fields

    known = {field.name for field in fields(RoiRecord)}
    data = {key: value for key, value in dict(payload).items() if key in known}
    extra = sorted(set(payload) - known)
    record = RoiRecord(**data)
    if extra:
        context = dict(record.context) if isinstance(record.context, dict) else {}
        context.setdefault("unrecognised_keys", extra)
        record.context = context
    return record


def is_roi_json_file(path: str | Path) -> bool:
    """True when *path* is a native ROI-set JSON (a dict with a ``"rois"`` list).

    ⚠ A **processing metadata sidecar is excluded**, even though it also carries
    a ``"rois"`` list: it saves the dataset's whole ROI set alongside the filter
    specs and the calibration, so on shape alone it looks exactly like a ROI
    set. This test is the weakest of the ``.json`` predicates — a shape, not a
    marker — so it must yield to the one file kind that identifies itself by
    name. Without this, saving in any format and re-opening the sidecar landed
    in the ROI Manager and failed with an unrelated ``RoiRecord.__init__()``
    error.
    """
    from .json_probe import as_probe
    from .save import METADATA_JSON_MARKER

    try:
        # Decided from the probe's keys and value kinds, never by decoding: a
        # top-level array (canonical MINFLUX JSON, possibly several GiB), an
        # object without a "rois" list and a sidecar are all ruled out. An
        # inconclusive probe answers no (formats.resolve_open deepens it).
        probe = as_probe(path)
        if not probe.conclusive:
            return False
        # A wrapped localization array makes the file data, whatever else it
        # holds (json_probe precedence), so a "rois" key after it cannot
        # change the answer with the file's size.
        return (bool(probe.has_key("rois")) and probe.kind("rois") == "array"
                and not probe.has_key(METADATA_JSON_MARKER)
                and not probe.wraps_localizations)
    except (OSError, TypeError, ValueError):
        return False


def record_from_imagej(roi) -> RoiRecord:
    coords = np.asarray(roi.coordinates(), dtype=float)
    roi_name = getattr(roi, "name", None) or "ROI"
    roi_type_name = getattr(getattr(roi, "roitype", None), "name", "").lower()
    if roi_type_name == "point":
        roi_type = "point"
        geometry = {"point": coords[0].tolist() if coords.size else [float(roi.left), float(roi.top)]}
    elif roi_type_name == "polyline":
        roi_type = "polyline"
        geometry = {"points": coords.tolist(), "closed": False}
    elif roi_type_name == "freeline":
        roi_type = "freehand_line"
        geometry = {"points": coords.tolist(), "closed": False}
    elif roi_type_name == "line":
        roi_type = "line"
        geometry = {"points": coords.tolist(), "closed": False}
    elif roi_type_name == "oval":
        roi_type = "oval"
        geometry = {"bounds": [float(roi.left), float(roi.top), float(roi.right - roi.left), float(roi.bottom - roi.top)]}
    elif roi_type_name == "rect" and getattr(roi, "multi_coordinates", None) is not None:
        from .roi_logic import rings_from_imagej_path
        roi_type = "composite"
        geometry = {"rings": rings_from_imagej_path(roi.multi_coordinates)}
    elif roi_type_name == "rect":
        roi_type = "rectangle"
        geometry = {"bounds": [float(roi.left), float(roi.top), float(roi.right - roi.left), float(roi.bottom - roi.top)]}
    else:
        roi_type = "polygon"
        geometry = {"points": coords.tolist(), "closed": True}
    return RoiRecord.create(roi_type, geometry, name=roi_name, coordinate_space="pixel")


def _bounds(geometry: dict[str, Any]) -> tuple[float, float, float, float]:
    if "bounds" in geometry:
        x, y, w, h = geometry["bounds"]
        return float(x), float(y), float(w), float(h)
    raw = geometry.get("points", [])
    if not len(raw) and "rings" in geometry:          # composite
        raw = [p for ring in geometry["rings"] for p in ring]
    if not len(raw):
        return 0.0, 0.0, 0.0, 0.0
    # (x, y) per vertex — robust to a mix of 2-D / 3-D points (a raw np.asarray on
    # an inhomogeneous list raises ValueError).
    pts = np.array([[float(p[0]), float(p[1])] for p in raw], dtype=float)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)
