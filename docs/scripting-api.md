# MINFLUX Viewer scripting & plugin API

`mfv` is the published Python surface for automating the running viewer. A
script in the Script Editor and a plugin from your own folder use the same
object: the script imports it as `mfv`, the plugin receives it as `ctx`.

**API version 1.6.** Adding a namespace, a function or a defaulted keyword is a
minor bump; removing or renaming anything is a major one. A plugin declares
what it was written against and the loader refuses to run it against an API
that has moved.

```python
import mfv

ds  = mfv.data.active()
loc = mfv.data.loc(unit="nm", filtered=True)
mfv.ui.log(f"{ds.name}: {len(loc)} localizations")
```

---

## Contents

- [Namespaces](#namespaces) · [`data`](#mfvdata) · [`roi`](#mfvroi) ·
  [`results`](#mfvresults) · [`plot`](#mfvplot) · [`view`](#mfvview) ·
  [`ui`](#mfvui) · [`run`](#mfvrun) · [`journal`](#mfvjournal) ·
  [`record`](#mfvrecord) · [`plugins`](#mfvplugins) · [`io`](#mfvio)
- [Writing a plugin](#writing-a-plugin)
- [Using libraries the viewer does not ship](#using-libraries-the-viewer-does-not-ship)
- [Script Editor documents](#script-editor-documents)
- [Folder processing and projects](#folder-processing-and-projects)
- [Compatibility and limits](#compatibility-and-limits)

---

## Script Editor documents

Each script opens in its own tab with independent text, undo history, output,
source encoding and Python variables. **File > Open** accepts multiple `.py`
files; a multi-file drop opens every explicitly named script. Opening never
executes code, including files with syntax errors. Reopening a path selects its
existing tab and preserves unsaved edits. Templates and recorded macros become
new unsaved tabs. A `*` marks unsaved changes; closing a tab or quitting the app
offers Save / Discard / Cancel. Closing just the editor window hides it and
preserves its tabs until it is reopened.
Ctrl+Tab / Ctrl+Shift+Tab cycle editor tabs. Unsaved-work prompts reveal a hidden
editor; update restarts resolve those prompts before launching the installer.

Successful opens and saves enter the application's file history. **File > Open
Recent Scripts** in the editor filters that same history to Python files; the
main **File > Open Recent** menu includes them too. Preferences > File controls
the number shown. The Log records opens, saves and run outcomes. Run Selection
uses the current tab's variables. `__name__` is `"__main__"`, and `__file__` is
the saved path (or an unsaved document label). Modules and viewer state are
shared across tabs; tabs are not separate Python environments.

The status line distinguishes **Generic Python**, **MINFLUX Viewer Python** and
**Python (type undetermined)**. It detects `mfv`/`minflux_viewer` references
without executing the file. An explicit header also identifies a viewer script:

```python
# minflux-viewer: script
import mfv
```

Recorded macros use `# minflux-viewer: macro`. These labels are advisory, not a
compatibility or security check; dynamic imports can escape static detection.
All scripts remain `.py` files and run in the current viewer's Python runtime.

## Folder processing and projects

**Templates > Process Folder** opens an editable copy of the bundled template.
Replace the marked `process_one(ds, parameters, check_cancelled)` block to
operate on each detached dataset. Discovery and processing run in a monitored
background task; dialogs and result tables stay on the GUI thread. Update the
operation version when changing your processing code. See [`mfv.io`](#mfvio)
for accepted formats, resume verification and output behavior. This is a batch
template, not a request to open every input in the viewer.

For code spread across files, a [folder plugin](#tier-2--a-folder-with-a-manifest)
already provides a manifest, entry point and relative helper imports. The
editor can edit several of those files in tabs, but does not yet provide a
project tree, dependency resolver or module reload system. Running an individual
tab does not execute its plugin entry point or set up package-relative imports;
launch the plugin through its menu. The editor does not change the process's
working directory or import path. For a saved script's adjacent data, use
`Path(__file__).parent` explicitly.

---

## Namespaces

| | |
|---|---|
| `mfv.data` | datasets, attributes, coordinates, filters — read *and* write |
| `mfv.roi` | regions of interest, masks, crops, what falls inside them |
| `mfv.results` | the shared results table |
| `mfv.plot` | line / scatter / histogram / image windows |
| `mfv.view` | the dataset-owned viewer windows |
| `mfv.ui` | log, status, parameter dialogs, file pickers, message boxes |
| `mfv.run` | background execution, progress, cancellation |
| `mfv.journal` | record a step so it reaches *Generate Method Text* |
| `mfv.record` | record viewer work as a reusable Python script |
| `mfv.plugins` | list plugins, write up or re-run their last run (since 1.3) |
| `mfv.io` | detached single-dataset file I/O and sequential CPU batches (since 1.4); MSR acquisitions and conversion (1.5); experimental script-only MSR writing (1.6) |

Statistics are deliberately **not** wrapped. SciPy is bundled; use
`scipy.stats` directly.

---

## `mfv.data`

```python
mfv.data.datasets()                 # every loaded dataset, in viewer order
mfv.data.active()                   # the active dataset, or None
mfv.data.get(ref=None)              # None | index | name | dataset object
mfv.data.index(dataset=None)        # its viewer index
mfv.data.properties()               # num_loc, num_traces, dimensions, ...

mfv.data.attr_names()
mfv.data.attr(name, itr="auto", vld_only=True, filtered=True)
mfv.data.loc(unit="nm", filtered=True, transformed=False)

mfv.data.add_attr(name, values)     # a computed per-localization attribute
mfv.data.create(xyz, tid=None, attrs=None, name="...")

mfv.data.filter_mask()
mfv.data.filter_specs()
mfv.data.set_filter(specs, replace=True)
mfv.data.clear_filter()
```

### Choosing an iteration

`itr` uses the application's own tokens, so a script and the UI agree on what a
value *is*:

| `itr` | meaning |
|---|---|
| `"auto"` *(default)* | what the viewer shows — `cfr`/`efc` at their effective measurement iteration, everything else the last valid value |
| `"last"` | the value at the global-maximum iteration. For `cfr`/`efc` this is the raw ≈0 value, which is usually not what you want |
| `"effective"` | `cfr`/`efc` at the iteration they were actually measured at |
| an `int` | that specific 0-based iteration |
| `"sum"` / `"average"` | pooled over all of a localization's iterations |

`vld_only=False` reads through the raw store including invalid rows. Those do
not align to the materialized rows, so `filtered` no longer applies and there
is no longer one value per localization.

### Coordinates

`loc()` returns `(N, 3)`, and the two units are **not** a conversion of one
another.

`unit="nm"` is the display view: the Z scaling factor applied, which is what
the viewer draws. `transformed=True` additionally applies the dataset's overlay
transform — **that is the frame ROI geometry is expressed in**, so use it when
comparing against a ROI.

`unit="m"` is the canonical raw store, `loc_x`/`loc_y`/`loc_z` exactly as the
file recorded them. Z scaling is a *view*, so dividing the nm values by 1e9
would give calibrated metres, off by the Z factor from what you asked for.
`transformed=True` is refused with `unit="m"`: an overlay transform is defined
in display space, so there is no raw-metre answer.

Returned coordinate arrays are independent writable copies. Internal views can
share read-only cached arrays, but editing a `loc()` result does not edit the
dataset. Runtime dataset keys and cache objects are not part of the public API.

### Adding an attribute

```python
loc = mfv.data.loc(filtered=False)  # add_attr needs every materialized row
mfv.data.add_attr("radius_nm", (loc[:, 0] ** 2 + loc[:, 1] ** 2) ** 0.5)
```

One value per localization of the **unfiltered** dataset. Afterwards it is
selectable in the histogram, filter, colour-by and attribute-plot lists like
any built-in attribute.

### Creating a dataset

```python
ds = mfv.data.create(points_nm, tid=trace_ids, name="drift corrected")
```

Coordinates are treated as final: the Z scaling factor is pinned to 1.0 so the
post-load chain does not estimate one and scale Z a second time.

### Filters

A spec is `{attribute, mode, lo, hi}` plus optional `itr`, `lo_inc`, `hi_inc`.
`mode` is `"per loc"` or one of the trace read-outs (`"trace mean"`,
`"trace median"`, …).

```python
efo = mfv.data.attr("efo", filtered=False)
mfv.data.set_filter([
    {"attribute": "efo", "mode": "per loc",
     "lo": float(np.median(efo)), "hi": float(efo.max())},
])
```

`replace=False` appends to the user's existing filter instead of replacing it.
Specs are persisted in the same re-evaluable form the Filter dialog writes, so
they survive save and reload.

---

## `mfv.roi`

```python
mfv.roi.list(region_only=False)     # stored ROIs for this dataset
mfv.roi.active()                    # what a command would act on
mfv.roi.selected()
mfv.roi.add(type, geometry, view="render", name="", color=None)
mfv.roi.remove(roi) · mfv.roi.select(rois)

mfv.roi.mask(roi)                   # boolean, one entry per localization
mfv.roi.points_in(roi)              # (N, 3) inside a region
mfv.roi.attr_in(roi, name)          # one attribute, inside a region
mfv.roi.crop(roi, exact_shape=True) # a new dataset restricted to the region

mfv.roi.geometry(roi) · mfv.roi.bounds(roi)
```

Coordinates are **display nm**. Geometry uses the store's own keys:
`{"bounds": [x, y, w, h], "angle": deg}` for a rectangle or oval,
`{"points": [...]}` for a polygon or line, `{"point": [x, y, z]}` for a point.

`mask`, `points_in`, `attr_in` and `crop` need a *region* type — `rectangle`,
`oval`, `polygon`, `freehand`. A line or point encloses no area and yields an
all-False mask rather than an error.

Coordinates, masks and attributes are row-aligned, which is what makes this
work:

```python
roi   = mfv.roi.active()
efo   = mfv.roi.attr_in(roi, "efo")
pts   = mfv.roi.points_in(roi)
assert len(efo) == len(pts)
```

A ROI created here is scoped to its dataset and its view family at creation. An
unscoped ROI is drawn in every view of every dataset, which is why `view=`
exists — `"render"`/`"scatter"` are one family, `"histogram"` and `"attribute"`
are their own.

---

## `mfv.results`

The shared table. **The same name always returns the same table**, so a plugin
run twice appends to the table the user already has rather than stacking
windows.

```python
t = mfv.results.table("Sites")
t.add_row(id=1, radius_nm=52.4, note="rim")
t.add_rows([{...}, {...}])          # far cheaper than a loop
t.from_arrays(x=xs, y=ys)           # replace contents; lengths must match
t.show()
t.save_csv(path)

t.columns() · t.column(name) · t.rows() · t.to_dict() · len(t)
t.clear() · t.hide() · t.close()
mfv.results.tables() · mfv.results.close(name) · mfv.results.close_all()
```

Rows may introduce columns as they go; a cell never written reads back as
`None` and saves as empty. `to_dict()` is ready for `pandas.DataFrame`.

Closing the window discards only the display — the named table survives, so a
script can keep appending and call `show()` again.

---

## `mfv.plot`

Every constructor returns a chainable handle.

```python
mfv.plot.line(x, y, label=None, title=None)
mfv.plot.scatter(x, y, color_by=None, symbol="o", size=5.0)
mfv.plot.hist(values, bins=None, bin_width=None)
mfv.plot.image(array, extent=(x0, y0, x1, y1), colormap="hot")
```

```python
(mfv.plot.line(r, excess, label="observed")
    .series(r, null, label="null", style="--")
    .labels(x="pair distance (nm)", y="observed / null")
    .legend(True)
    .grid(True)
    .show())
```

Handle methods: `series`, `labels`, `legend`, `log(x=, y=)`, `grid`, `range`,
`clear`, `show`, `close`, `save_png(path)`. Line styles are `-`, `--`, `:`,
`-.`; symbols are `o s t d + x p h star`.

`image()` takes `extent` in nm so the image lands in data coordinates rather
than pixel indices.

---

## `mfv.view`

```python
mfv.view.render(orientation="XY")
mfv.view.scatter(color_by="tid")
mfv.view.histogram(attribute="efo")
mfv.view.attribute_plot(x="idx", y="efo", z=None, c=None)
mfv.view.console() · mfv.view.script_editor()
mfv.view.snapshot(path, view="render")
mfv.view.refresh()
```

Viewer windows are dataset-owned: one per dataset, reused. Calling `render()`
twice raises the existing window rather than opening a second.

`snapshot()` captures what is on screen — the exact zoom, filters and channels
the user is looking at — not a re-render.

`mfv.view.volume()` and `mfv.view.lut()` are published but **unavailable**;
they raise with the reason. Use the render window's own View menu and the LUT
dialog.

---

## `mfv.ui`

```python
mfv.ui.log(message, level="INFO", dataset=None)
mfv.ui.status(text, fraction=None)

params = mfv.ui.ask({"radius_nm": 25.0, "method": ["mean", "median"],
                     "normalise": True})
if params is None:
    return                          # the user cancelled

mfv.ui.info(msg) · warn(msg) · error(msg) · confirm(msg) -> bool
mfv.ui.choose_file() · choose_files() · choose_dir()
mfv.ui.drop_files(paths)             # replay an interactive OS drag-and-drop
```

`ask()` builds the dialog from the defaults you give: `bool` → checkbox,
`int`/`float` → spin box, `str` → line edit, a list → dropdown. It returns a
dict of the same keys, or **`None` if cancelled** — check for that before
proceeding. Use it rather than building your own dialog: it keeps a plugin free
of Qt.

---

## `mfv.run`

Long work belongs here, not on the GUI thread.

```python
def work(task):
    total = len(items)
    for i, item in enumerate(items):
        task.check_cancelled()              # cooperative stop
        task.progress(i, total, "measuring")
        ...
    return result

def done(result):
    mfv.results.table("Out").add_rows(result.rows).show()

mfv.run.background(work, on_done=done, name="my analysis")
```

The worker **touches no Qt widget and no viewer state**: capture what you need
first, and apply the result in `on_done`, which runs on the GUI thread. A
failure goes to `on_error` if you give one, and to the Log otherwise — never
silently.

The returned handle's `is_running()` is true only while queued, running or
stopping, and false after success, failure or cancellation. Tasks are visible in
the monitor while queued. Error callbacks receive a `RuntimeError` subclass with
`exception_type`, `worker_traceback` and `code` diagnostics; these are plain values,
not retained worker frames. A stop request does not undo an already committed file.
Shared admission bounds ordinary queued/running jobs (default 32). Supported
large operations share an adjustable estimated-memory budget (default 25% of
physical RAM, separate from coordinate-cache retention). Exceeding admission
reports an error, with code `resource_admission` for submission refusals, without
waiting on the GUI thread. These estimates do not cap process RSS or arbitrary
user-script/native allocations. Configure them in Preferences > Data.

The task appears in **Help ▸ Task Monitor** with a working *Request stop*
button. Cancellation is cooperative: a thread cannot be killed, so the work
stops when it next calls `task.check_cancelled()` (or `task.progress()`, which
is also a checkpoint). Work with no checkpoint runs to completion, and the
monitor says so.

---

## `mfv.journal`

```python
mfv.journal.record("analysis", "Measured dimer distances",
                   dataset=ds, radius_nm=25, replicates=99)
```

Records the run so it reaches **Plugins ▸ Generate Method Text**, and writes a
Log line so it is visible while the session runs. Pass the parameters actually
used, not the defaults. Categories: `load`, `filter`, `transform`, `analysis`,
`export`, `plugin`, `other`.

---

## `mfv.record`

**Plugins ▸ Macro Recorder** captures known viewer actions as ordinary `mfv`
Python. Display-only calls can be removed with *Silent mode*; actions whose
parameters have not yet been instrumented remain visible as `TODO` comments
rather than becoming misleading code.

The editor also opens it from **Tools > Macro Recorder**. Python is currently
the only recording language. The status shows how many steps still need manual
code. Pause excludes subsequent journal events; Resume preserves earlier steps.
Create Script opens a new tab; Save adds the macro to recent scripts. Running a
marked recorded macro in the editor suppresses recording of its synchronous
replay, and restores the previous recording state afterwards.

Coverage is deliberately explicit: applied filter bounds, recordable `mfv`
calls and instrumented plugin outcomes can carry executable code. A menu
request without a recorded outcome is labelled as a request, never proof that
a cancelled dialog performed the operation. Other processing outcomes remain
TODOs. Replay is not yet a complete capture of every GUI operation, and does
not automatically reload the original datasets or select their channels.
Check dataset scope and every TODO before using a recording as a batch recipe.

```python
mfv.record.start()                     # clears and begins a new recording
mfv.record.start(clear=False)          # resume the visible recording

# Plugins can contribute an exact outcome while recording is active.
mfv.record.step(
    "mfv.data.add_attr('radius_nm', radius_nm)",
    gui_class="gui_free",
    summary="Added the radius attribute",
)

steps = mfv.record.steps()             # immutable RecordedStep snapshots
code = mfv.record.script(silent=True)  # omit GUI_ONLY presentation calls
mfv.record.stop()                      # pause; captured steps remain
```

The GUI classes are `gui_free` (no interaction), `gui_result` (the recorded
data outcome of an interaction), and `gui_only` (presentation). Record the
accepted value or resulting geometry/matrix, never mouse coordinates or
keystrokes. Calling `step()` while paused is a no-op, so plugin code can call it
unconditionally.

---

## Writing a plugin

Plugins live in folders **outside** the application, so they are yours and are
not shared with other users of the same machine:

| Root | Path |
|---|---|
| Per-user *(the default)* | `%APPDATA%\MINFLUX Viewer\plugins`<br>`~/Library/Application Support/MINFLUX Viewer/plugins`<br>`~/.local/share/minflux-viewer/plugins` |
| Portable | `plugins/` beside the application |
| Extra | anything added in **Preferences ▸ Plugin ▸ Plugin folders** |

### Tier 1 — a single file

Drop `My_Project_Tool.py` in the folder. It becomes one menu entry, *My Project
Tool* (underscores become spaces, Fiji-style). Define `run(ctx)`, or just write
a script — importing it runs it.

### Tier 2 — a folder with a manifest

```toml
# plugin.toml
[plugin]
id          = "embl.hlyb_dimer"      # reverse-DNS, unique, stable
name        = "HlyB/D Dimer Distance"
version     = "1.2.0"
author      = "…"
description = "Short sentence shown as the menu tooltip."

[menu]
path     = "Plugins > HlyB"          # optional nesting
entry     = "Dimer Distance..."
keywords = ["dimer", "ecoli"]        # extra Command Finder search terms

[run]
module   = "main"                    # main.py in this folder
callable = "run"                     # def run(ctx): ...

[requires]
mfv_api = ">=1.0,<2.0"
app     = ">=0.4.2"
python  = ["scikit-image>=0.24"]
```

#### `[method]` — the write-up, declared once

A plugin that declares a `[method]` block gets two things for free: *Generate
Method Text* renders a complete method section for every run of it, and the
Macro Recorder emits a line that re-runs it with the same answers.

Write the prose **once**, with parameter values left as `{slots}`. The values a
run actually used are substituted at write-up time, so the text cannot drift
out of step with the numbers it quotes.

```toml
[method]
title       = "Short-range pair analysis of inferred label sites"
description = "One or more paragraphs: what the method is and what it claims."
workflow    = [
  "Traces with at least {min_locs} localization(s) contributed a centroid.",
  "Repeats were consolidated within {merge_nm}.",
]
limitations = "What the result is not. Optional but strongly encouraged."
citations   = [{ text = "Author et al. 2026", url = "https://doi.org/..." }]

[[method.inputs]]
name        = "merge_nm"      # what a {merge_nm} slot refers to
label       = "same-site diameter"
unit        = "nm"            # appended automatically: {merge_nm} -> "4 nm"
description = "Shown beside the value in the Parameters block."

[[method.inputs]]
name   = "null_model"
replay = false                # configured by the run, not asked for

[[method.outputs]]
name  = "band_ratio"
label = "observed/null ratio"
```

Then record what the run used, once, at the end of it:

```python
ctx.journal.record("analysis", "Ran the pair analysis", dataset=ds,
                   min_locs=10, merge_nm=4.0, band_ratio=2.04)
```

That is all. The runner knows which plugin is executing, so the entry is
attributed to it automatically; nothing else has to be wired up.

**Rules worth knowing.**

- A slot with no recorded value renders as `<name not recorded>` and is listed
  at the end of the section. It is never silently dropped — a paragraph that
  quietly loses a number it promised to state cannot be checked.
- Declared **inputs** are what a replay feeds back to your `ctx.ui.ask()`
  dialog. Mark a setting the run *derived* rather than asked for with
  `replay = false`, so a recorded script does not appear to set it.
- Declared **outputs** are reported but never replayed: they are results.
- `{slots}` are a plain scan, not `str.format`, so a brace in your prose is
  safe and no attribute access is reachable from a template.
- A malformed block is a manifest error: the plugin is listed with the reason
  rather than silently producing no method text.
- The block is optional. Without one, a run still appears in the generated
  text as its plain log line, exactly as before.

### `mfv.plugins`

Reading it back, or writing up without opening the menu (since 1.3):

```python
mfv.plugins.list()                      # id, name, menu path, has_method
mfv.plugins.find("embl.my_tool")        # its entry; raises if not installed
mfv.plugins.method("embl.my_tool")      # its [method] block, or None
mfv.plugins.method_text("embl.my_tool") # the last run of it, written up
mfv.plugins.last_run("embl.my_tool")    # the values that run used
mfv.plugins.run("embl.my_tool", answers={"min_locs": 10})
```

`run(answers=…)` stages the answers for the **next** `ctx.ui.ask()` the plugin
makes, so the dialog is answered from the recording instead of by hand. Keys
the plugin does not ask for are ignored, and keys it asks for but the recording
lacks keep the plugin's own defaults — so a recording still replays after the
plugin gains a parameter, with the new one at its default.

### An example `main.py`

```python
# main.py
def run(ctx):
    roi = ctx.roi.active()
    if roi is None:
        ctx.ui.error("Draw a region first, then run this again.")
        return

    p = ctx.ui.ask({"radius_nm": 25.0})
    if p is None:
        return

    def work(task):
        return analyse(ctx.roi.points_in(roi), **p, progress=task.progress)

    def done(result):
        ctx.results.table("Sites").add_rows(result.rows).show()
        ctx.journal.record("analysis", "Measured sites", **p)

    ctx.run.background(work, on_done=done)
```

### Rules worth knowing

- **Import your own helper modules relatively**: `from .utils import thing`. An
  absolute `import utils` is a single global name and cannot be isolated, so it
  is refused rather than silently sharing another plugin's module.
- The plugin body is imported the first time its menu entry is used, so a
  plugin that imports a heavy library costs nothing at startup.
- A plugin that cannot run still appears in the menu and explains why when
  clicked — a broken manifest, a missing module, an API mismatch, a missing
  package.
- The first time you run a plugin from a new folder you are asked to accept
  that folder. Plugins are ordinary Python with full access to your files and
  the application, exactly like a Fiji plugin. There is no sandbox.
- After editing a plugin, use **Preferences ▸ Plugin ▸ Rescan now**.

---

## Using libraries the viewer does not ship

**Preferences ▸ Plugin ▸ Python packages.** Two routes:

**Point at an environment you already have.** Add its `site-packages` folder.
Nothing is downloaded. The folder must be built for the same Python
(CPython 3.12 on the same platform); a mismatch is refused with the reason.

**Let the application install a package.** Type a requirement (`scikit-image`,
`pandas==2.2.0`) and it is fetched into a managed per-user folder.

Both are **appended** to the import path, so the application's own NumPy,
SciPy, Qt and HDF5 keep import priority. Managed installation protects `numpy`,
`scipy`, `scikit-learn` (including `sklearn`), `PyQt5/6`, `PySide2/6`, their Qt/SIP/
Shiboken runtime distributions, `pyqtgraph`, `h5py`, `zarr` and `tifffile`.
External roots containing a conflicting Qt binding are refused; other protected
packages produce a warning. Appending paths is not a native-library sandbox or
a guarantee that arbitrary packages are ABI-compatible. Named index requirements
are supported; direct URLs/local wheels are not accepted by the managed installer.

Only pre-built wheels are installed, and dependencies are not pulled in
automatically; add any you need explicitly. Deep-learning stacks (PyTorch,
TensorFlow) are out of scope here: they are very large, pin their own NumPy and
ship their own OpenMP runtime, which collides at the DLL level. Run those in a
separate environment.

### Matplotlib and separate environments

Matplotlib needs compatible wheels and its additional dependencies. The managed
installer installs one requested package without dependencies; adding only
`matplotlib` can therefore leave imports missing. Install its required supporting
packages explicitly or add an already complete compatible `site-packages`
folder. The application's own NumPy keeps priority.
Depending on the Matplotlib version, supporting packages include `pillow`,
`contourpy`, `cycler`, `fonttools`, `kiwisolver`, `pyparsing`, `python-dateutil`
and `six`. Follow the installed version's dependency requirements. Managed
installation runs in a separate process so pip's import hooks stay outside the
viewer.

For a figure saved to disk, use a noninteractive backend before importing `pyplot`:

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

values = mfv.data.attr("efo", filtered=True)
fig, ax = plt.subplots()
ax.hist(values, bins=50)
ax.set_xlabel("EFO (Hz)")
fig.savefig("efo_histogram.png", dpi=200)
plt.close(fig)
```

Interactive figures can use `QtAgg` with the viewer's PyQt6 binding, on the GUI
thread; use `plt.show(block=False)` so the viewer keeps its event loop. Backend
selection affects the shared process and should be made before creating figures.
See the [Matplotlib backend documentation](https://matplotlib.org/stable/users/explain/backends.html).
Development-runtime plotting checks do not establish that the managed installer
supplies every dependency or that plotting works in a frozen executable.

Adding another environment's `site-packages` extends the existing interpreter;
it does not activate that environment. A genuinely different Python/venv must
run as a separate process, which has no access to the live `mfv` module or its
Qt objects. Exchange saved data/results, or install the viewer package in that
environment and use detached `minflux_viewer.api.io`. The editor currently has
no external-interpreter selector. See [Python's venv documentation](https://docs.python.org/3/library/venv.html).

---

## `mfv.io`

Synchronous CPU operations, with no window creation, viewer registration or
automatic density, precision or anisotropy computation. In standalone Python
use `from minflux_viewer.api.io import load, save, batch`; no running viewer or
Qt application is needed. In the viewer, use `mfv.run.background` around these
operations, never hand a worker a live viewer dataset.

```python
ds = mfv.io.load(path, apply_sidecar=False)
paths = mfv.io.save(ds, output, fmt="npy", content="raw", filter_mode="flag")
```

Inputs: one dataset in NPY, NPZ, MAT, JSON, delimited tables or marked application
dataset Zarr (directory/package). Generic tables must already be interpretable
without a mapping dialog. MSR and multi-member Zarr projects are refused by this
single-dataset function; use `mfv.io.msr.read` for explicit MSR acquisition access.
Optional sibling processing recipes are opt-in; embedded Zarr state is intrinsic.
An explicitly requested unreadable/invalid recipe, calibration or unrestored
transform is an error. Enabled filters whose attributes are not materialized
are refused: this CPU path cannot silently defer them to a GUI post-load chain.
Load without the sidecar and explicitly prepare/apply processing when needed.
Disabled filter specifications remain inactive. I/O reports invalid requests
with `ValueError`/`TypeError` and filesystem failures with their native exceptions
(including `FileExistsError`); batch callback exceptions propagate unchanged.
Outputs: NPY, MAT, JSON, CSV, Zarr or Zarr package. `.msr` is not one of them;
see [`mfv.io.save_msr_experimental`](#mfviosave_msr_experimental--experimental-msr-writing-since-16)
for the experimental, script-only writer. Ordinary outputs include a
processing recipe; Zarr embeds processing. No overlay siblings or external images
are implicitly gathered. Zarr requires `content="raw"`. Snapshot `filter_mode`
is `"flag"` (keep rows) or `"apply"` (drop filtered rows). Saving never overwrites
an existing data file, directory or sibling recipe, including a destination
another program creates while the save runs. This applies to every supported
output format, including Zarr stores and packages. Caller owns detached data
during the call; synchronous I/O is not an automatic snapshot of live GUI state.

```python
def process(ds, parameters, check_cancelled):
    check_cancelled()
    # CPU-only processing of this private dataset. Modify it in place or
    # return a replacement dataset. No Qt widgets or viewer-state calls.

def work(task):
    return mfv.io.batch(
        input_paths, output_directory, process,
        operation="my-processing@1", parameters={"radius_nm": 25.0},
        fmt="npy", content="raw", filter_mode="flag",
        apply_sidecar=False, resume=True,
        check_cancelled=task.check_cancelled, progress=task.progress,
    )

mfv.run.background(work, on_done=lambda rows: mfv.ui.log(f"{len(rows)} outputs verified"))
```

Batch is sequential and **fail-fast**. An exception propagates; previously
committed items remain intact. Each input gets a stable `item-<path hash>` owned
directory with data, recipe where applicable and `receipt.json`. Publication is
a same-filesystem staged-directory rename. Stages are cleaned on handled failure
or cancellation; a process crash may leave an uncommitted hidden stage, which
is never treated as completed work. No data is added to the viewer.

Resume verifies the operation ID, parameters, application version, options,
source/optional-recipe SHA-256 and every output file SHA-256. A mismatch refuses
the item without overwriting it. **Change the operation ID/version when callback
code changes**; code identity is not inferred. Parameters must be finite JSON
values with string dictionary keys; captured values are copied independently
per callback. Receipts contain absolute source paths and processing parameters;
consider that before sharing outputs. They detect accidental changes, not an
attacker able to rewrite both files and receipts. Hashing costs I/O: sources
are checked before and after processing, and resume re-reads output files.

`check_cancelled()` runs between phases and during hash chunks. Supply the same
checkpoint to your algorithm. Native reads/writes finish before their next
checkpoint. The final checkpoint is before publication, not after a commit.
`progress(done, total, label)` reports the item about to be processed; it is
not called after the final commit. Returned rows contain `source`, `output_dir`
and `status` (`"written"` or `"resumed"`). GUI delivery cancellation cannot undo
already committed files. Batch does not retain loaded datasets between items;
callbacks must not retain them either if bounded memory is needed. There is no
quota for arbitrary callback/native allocations or GPU execution.

Inputs and output trees must not overlap; duplicate inputs, links/junctions
inside inventories and unsupported file types are refused. File inventories
are limited to 100,000 files and receipts to 16 MiB; empty directories are not
fingerprinted. In-process destination locks serialize writers; other processes
must not modify the same inputs/outputs concurrently. Publication is not a
power-loss durability or cross-process transaction guarantee. The Process Folder
script demonstrates background discovery, CPU processing and GUI-only reporting.

## `mfv.io.save_msr_experimental` — experimental MSR writing (since 1.6)

> **Experimental and risky.** The viewer's menus do not save `.msr`: an `.msr`
> file is kept for original raw acquisitions. This function writes one with
> MINFLUX Viewer's reverse-engineered writer. The result is **not** an original
> acquisition. It holds the datasets' current canonical arrays, including any
> correction applied to them in the session, so its coordinates can differ from
> the instrument's. When the datasets came from a `.msr` that still exists, the
> copy keeps that acquisition's identity (dataset IDs, measurement and image
> stacks) and replaces only the MINFLUX data, so other tools cannot tell it from
> the original. Imspector and other software may fail to open it, or may present
> it as raw data. Keep the original acquisition unchanged and use MINFLUX Viewer
> Zarr (`.zarr`) for processed work.

It is available only to code: the Script Editor, a plugin, or headless Python
such as a Jupyter notebook.

```python
# In the viewer (Script Editor or plugin)
path = mfv.io.save_msr_experimental(mfv.data.active(), r"D:\Exports\copy.msr")

# Standalone, without a running viewer
from minflux_viewer.api.io import msr, save_msr_experimental

with msr.read(r"D:\Data\one.msr") as acquisition:
    dataset = acquisition.dataset(0)
save_msr_experimental(dataset, r"D:\Exports\one_copy.msr", log=print)
```

`datasets` is one dataset or a sequence of them, such as the channels of one
overlay; each becomes a MINFLUX stack of the same file, with its processing
state (Z scaling factor, transform, filters) stored inside it. Datasets that
share an acquisition ID (a duplicate, a crop or the time channels of one
acquisition) cannot go into one file and raise `ValueError`. ROIs drawn in this
session are not added; ROI records the dataset was loaded with travel in its
metadata and come back when the file is opened, even if they were deleted since.
When every dataset came from one `.msr` that still exists, that file's container
is copied and only the MINFLUX payloads are replaced. Otherwise a minimal
container is written that only this application reads. `log(message)`, when
given, receives the warning and the writer's note saying which container was
produced; without `log`, standalone code is not told, so pass `log=print`.

The path must end in `.msr` and must not exist; use an absolute path (a relative
one resolves against the process's working directory). An existing file, such
as the original acquisition, is never replaced (`FileExistsError`). The file is
staged beside the target and published only when complete, in one file-system
step that also refuses a file another program created there in the meantime.
The function returns the path written; invalid arguments raise `TypeError` or
`ValueError`.

**Every call shows the warning**, before anything is written, whatever the
warning filters say: a blanket `warnings.filterwarnings("ignore")` does not hide
it. It is `ExperimentalMsrExportWarning` (also importable from
`minflux_viewer.api.io` and available as `mfv.io.ExperimentalMsrExportWarning`),
displayed through Python's warning display, so it appears in the Script Editor's
output, in a notebook cell or on stderr, and `warnings.catch_warnings(record=True)`
or `pytest.warns` still capture it. The same text goes to `log` when one is
given. Inside the viewer, `mfv.io.save_msr_experimental` also writes it to the
Log at WARN level, including from a worker thread (`mfv.run.background`), where
the entry reaches the Log once the GUI thread is free; the Log can then show it
twice if `log` writes there too. In a worker, pass `log=task.log` and detached
datasets, never a live viewer dataset.

## `mfv.io.msr` — acquisitions and conversion (since 1.5)

This service uses the same component exporter as the MSR Reader. It creates no
windows and never adds datasets to the running viewer. Standalone use:

```python
from minflux_viewer.api.io import msr

job = msr.job()
job.add_file(r"D:\Data\one.msr")
job.add_folder(r"D:\Data\batch", recursive=True)
job.include("all")
job.output(data_format="npy", directory=r"D:\Exports", conflict="skip")
report = job.convert()
```

`include("all")` is the default: `mfx`, `mbm`, `sequences`, `images`, `metadata`
and `search`. Pass individual component names to narrow it. Components absent
from a source are not invented. `output` accepts one format or a list from
`zarr`, `mat`, `npy`, `json`, `csv`; CSV is the existing canonical table format.
Numeric formats have native sequence JSON, marked MBM/source metadata JSON,
search-array NPY and calibrated OME-TIFF companions. Viewer Zarr embeds its
supported components; selecting sequences/metadata also writes standalone JSON.
MBM-only requests use a flat numeric format; Zarr requires localization data.
Image-only sources produce OME-TIFF without a fake localization dataset.

Flat MINFLUX tables also have a standard processing sidecar named
`<stem>_mfx_viewer_metadata.json`. One sidecar accompanies equivalent flat tables
of every format with that stem. Keep it with the tables: it carries
the acquisition ID/date, native acquisition record (including sequences and ROI
metadata), and selected reference-bead measurements, names and used-bead set.
It needs neither the source MSR nor the other native JSON companions to restore
this context. Its `data_stem` reference is independent of the output extension.
Different acquisitions or raw/baked processing states need different stems.
Shared-recipe checks cover direct, scripted, overlay-group and metadata-only
saves in their final destination, including adjacent viewer-saved MSR files.
Adding another format in a Reader conversion accepts an existing compatible
recipe: skip keeps it unchanged, and error/overwrite may refresh it. The report
marks that recipe as `shared`. Existing numeric tables and other companions
still follow the selected conflict policy; skip is not verified resume.
Older extension-bearing sidecars remain readable as a fallback; the universal
sidecar takes precedence. The viewer keeps its usual recipe
confirmation; scripts explicitly opt in with `mfv.io.load(..., apply_sidecar=True)`.

The sidecar's `generated_by` block records `name: "minflux-viewer"`, the running
application `version`, and `created` as a timezone-aware ISO-8601 timestamp.
It describes the metadata writer, separately from the original acquisition date.
A preserved shared sidecar keeps its original producer version and date even if
another format is added later; rewriting it refreshes that information. This
block is ignored when checking processing-recipe compatibility.

Numeric JSON uses standard JSON `null` for NaN and either infinity. Both JSON
readers restore these as NaN; the sign of infinity is not retained. Finite
numbers retain round-trip precision. Writing uses bounded chunks; large text
exports and JSON reloads can still take substantially longer than binary formats.

Keep the marked metadata JSON beside flat MBM tables when moving an export.
Opening a `<stem>_mbm.mat/npy/json/csv` table uses `<stem>_mbm_metadata.json`
for bead names and the recorded used-bead set, and `<stem>_metadata.json` for
DID-linked acquisition ROIs. It does not reopen the original MSR or read the
large localization table. A bare table remains readable with numeric bead IDs.
Malformed or incompatible marked metadata is reported, not silently applied.

The selected numeric formats apply to MINFLUX/MBM tables. The `search`
component preserves the instrument's native arrays under `grd/search*` as
additional `.npy` files, independently of those table formats, retaining their
shapes and structured field types. It is not a dataset find/filter operation.
Search-group attributes are included with `metadata`. Self-contained Zarr
also retains supported search content internally; the `search` option controls
the additional NPY companions.

`metadata` also writes `metadata_tree.json`: one self-contained hierarchy per
source file, containing every parsed dataset's native groups/arrays and all
`.zattrs`, including nodes with attributes alone. Each node has `name`, `path`,
`kind`, `zattrs` and a list of `children`; absent attributes are `null` and an
explicitly empty `.zattrs` is `{}`. Array headers and structured-field descriptors
are metadata, not numeric records. Images with a unique owning DID appear below
that dataset; other image descriptors remain at file level. The complete tree
ignores numeric dataset/field exclusions. Existing flat metadata companions remain
available. Metadata size follows the source attributes/headers, not localization
or pixel count; large native documents can still produce large JSON files.
Serialization streams to the staged file, without building a second full JSON
string. No localization chunks or image pixels are serialized into this tree.

Folders use their own `recursive=False` default. Inputs are deduplicated by
resolved source path. `plan()` discovers sources and their output directories
without parsing them; content filenames are determined after parsing.
`output(layout="mirror")` preserves input-folder subdirectories. Otherwise each
source gets its own directory. Colliding output names are refused before any
conversion writes; choose distinct destinations or a mirrored folder layout.
Links/junctions are refused, folder scanning is bounded, and output cannot be
inside an input folder. Empty folders return an empty result.

**This is a weaker batch contract than `mfv.io.batch`.** Conflict `"skip"` means
an output path already exists; it does not verify its content. There are no
receipts or content-verified resume. `"error"` is the default; `"overwrite"`
replaces supported outputs through their staged writers. Publication is per
output/component, not one transaction for a whole source or batch. A failed or
cancelled source may have earlier completed outputs. Source results explicitly
report `completed` or `failed`, with an error on failure. A stopped execution
also records the interrupted source as `stopped` and unstarted sources as
`pending`. Every primary numeric file, Zarr store and image output is linked
alongside the metadata companions, with its written/skipped/shared status. Known I/O/format errors
continue by default; `continue_on_error=False` raises instead. Unexpected errors
propagate. Native file reads/writes finish before their next checkpoint.

`to_config()` returns a private, versioned configuration; `msr.from_config(config)`
recreates it. No configuration is shared with another job or Reader. The Reader's
Copy Python action uses this round trip. Run long conversions in the background:

```python
mfv.run.background(
    lambda task: job.convert(progress=task.progress,
                             check_cancelled=task.check_cancelled),
    on_done=lambda report: mfv.ui.log(str(report)),
    on_cancel=lambda: mfv.ui.log(str(job.report)),
    name="Convert MSR acquisitions",
)
```

`progress(done, total, label)` and `check_cancelled()` are optional callbacks.
Checkpoints run between files and component phases. Stop requests retain outputs
that already completed. The original checkpoint exception propagates, with its
partial report attached as `exception.report`; `job.report` also returns a
detached copy after completion, failure or cancellation. The Reader displays
that report when stopped. Output paths expand environment variables and `~`.

For inspection or detached dataset construction:

```python
with msr.read(r"D:\Data\one.msr") as acquisition:
    print(acquisition.entries)       # key, title, DID, stack index, raw-row count
    key = acquisition.entries[0]["key"]
    dataset = acquisition.dataset(key)
    sequences = acquisition.sequences(key)
    beads = acquisition.mbm(key)
    metadata = acquisition.metadata(key)
    images = acquisition.images      # series descriptors; no pixels decoded
```

Use a source key or zero-based entry index. A unique dataset label is accepted;
an ambiguous label raises. `dataset()` returns a complete detached dataset with
native metadata and MBM naming, without GUI post-load computations. `sequences()`
returns native documents and thread descriptions. `mbm()` returns independent
points, naming and used-bead metadata. `metadata()` returns the original native
node attributes. `image(raw_index)` returns a lazy source that must be closed
separately. Acquisition closure releases the parse; already returned datasets
remain valid. Parsing currently decodes all localization entries; this is not a
promise of selective or header-only MINFLUX decoding.
`acquisition.diagnostics` retains parser warnings. A source that declares a
MINFLUX data stack which cannot be decoded is refused, rather than exposed as a
silently incomplete acquisition.

Conversion JSON metadata identifies itself with the top-level
`"minflux_viewer_msr_export": {"schema": 1, "kind": "..."}` marker. Kinds are
`manifest`, `file_metadata`, `source_metadata`, `metadata_tree` and `mbm_metadata`. The remaining
fields identify source, dataset and correction provenance, with the payload in
`content`. Explicit opens show these documents read-only; folder drops exclude
them from localization loading. They are separate from processing recipes and
never apply filters or transforms. Native sequence JSON retains top-level `Itr`
and adds `minflux_viewer_source` for dataset/thread links.

## Compatibility and limits

Every name the original scripting API published still works:
`mfv.get_active_dataset()`, `get_datasets()`, `get_dataset()`, `get_attr()`,
`get_loc()`, `log()`, `show_console()`, `mfv.viewer.*` and `mfv.ScriptError`.
They are aliases onto the namespaces, so there is one implementation of each
behaviour.

One behaviour change: `get_attr(name)` now resolves `cfr`/`efc` to their
effective iteration, so it agrees with the Filter dialog where the old direct
read did not.

- Scripts are trusted local Python, not sandboxed.
- A script runs on the GUI thread. Use `mfv.run.background` for the slow part
  rather than expecting the whole script to run off-thread — only you know
  which part of it is free of Qt.
- While a script runs, its Script Editor output receives `print` and warnings
  from every thread. Text from other threads (a background task, a plain
  `threading.Thread`) is passed to the GUI thread, so it appears when the GUI
  thread next processes events — at the latest once the script has returned.
- `mfv.ScriptError` (an alias of `mfv.ApiError`) is what the API raises for
  misuse, with a message written for whoever wrote the script.
