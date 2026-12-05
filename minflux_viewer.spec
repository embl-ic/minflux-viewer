# -*- mode: python ; coding: utf-8 -*-
#
# PyInstaller spec for MINFLUX Viewer — one-directory build.
#
# Cross-platform: Windows and Linux ship the COLLECT folder, macOS wraps it in
# a .app. Build on the platform you are shipping for; there is no cross-build.
#
# Build (Windows):
#   poetry sync --with build
#   .\.venv\Scripts\python.exe tools\vendor_pip.py
#   .\.venv\Scripts\python.exe -m PyInstaller --clean --noconfirm minflux_viewer.spec
#
# Build (macOS / Linux):
#   poetry sync --with build
#   .venv/bin/python tools/vendor_pip.py
#   .venv/bin/python -m PyInstaller --clean --noconfirm minflux_viewer.spec
#
# PyInstaller is pinned in pyproject.toml's optional "build" group and locked
# in poetry.lock with everything else, so a build is reproducible from the
# lock; ``poetry sync --with build`` installs exactly that set.
#
# The vendor_pip step is required and is NOT optional on a fresh clone -- see
# the resources/pip guard below. Do not use a global ``pyinstaller`` command;
# it cannot see project packages.
#
# Output:  dist/minflux_viewer/  (dist/MINFLUX Data Viewer.app on macOS)

from pathlib import Path
from contextlib import contextmanager
import importlib.util
import os
import re
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH)   # repo root (where this .spec lives)

# PyInstaller analyzes whichever Python environment launched it.  Building via
# a global ``pyinstaller.exe`` can otherwise produce an apparently successful
# bundle with all project-only dependencies missing.  Fail before Analysis with
# an actionable message instead of shipping an executable that crashes at boot.
REQUIRED_BUILD_MODULES = {
    "PyQt6": "PyQt6",
    "numpy": "numpy",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "pyqtgraph": "pyqtgraph",
    "PyOpenGL": "OpenGL",
    "h5py": "h5py",
    "zarr": "zarr",
    "tifffile": "tifffile",
    "openpyxl": "openpyxl",
    "psutil": "psutil",
    "msr-reader": "msr_reader",
    "roifile": "roifile",
}
missing_build_packages = [
    package
    for package, module in REQUIRED_BUILD_MODULES.items()
    if importlib.util.find_spec(module) is None
]
# The interpreter to name in build instructions: the project venv on *this*
# platform. These messages used to hand a macOS or Linux user Windows commands.
VENV_PYTHON = (
    ".\\.venv\\Scripts\\python.exe" if sys.platform == "win32" else ".venv/bin/python"
)
if missing_build_packages:
    raise SystemExit(
        "Cannot build MINFLUX Viewer: the build interpreter is missing "
        f"{', '.join(missing_build_packages)}.\n"
        f"Build interpreter: {sys.executable}\n"
        "Run `poetry sync --with build`, then build with the project "
        f"interpreter: `{VENV_PYTHON} -m PyInstaller --clean --noconfirm "
        "minflux_viewer.spec`."
    )

# pip is a GENERATED build input (tools/vendor_pip.py) and is deliberately not
# committed, so a fresh clone does not have it. Without this guard PyInstaller
# dies inside Analysis with "Unable to find '...resources/pip' when adding
# binary and data files", which says nothing about how to fix it.
PIP_PAYLOAD = ROOT / "resources" / "pip"
if not (PIP_PAYLOAD / "pip").is_dir():
    raise SystemExit(
        "Cannot build MINFLUX Viewer: resources/pip is missing.\n"
        "It is generated rather than committed, so a fresh clone must create "
        "it first:\n"
        f"    {VENV_PYTHON} tools/vendor_pip.py\n"
        "That vendors the pinned pip wheel the managed package installer needs "
        "(Preferences > Plugin). pip has to ship as ordinary files on disk -- "
        "frozen into the module archive it fails in its own vendored distlib."
    )

# App version, parsed from the package without importing it.
VERSION = re.search(
    r'__version__\s*=\s*"([^"]+)"',
    (ROOT / "minflux_viewer" / "__init__.py").read_text(encoding="utf-8"),
).group(1)

# Windows version resource, built from the same VERSION so the shipped .exe
# reports its version in Explorer's Properties dialog (and to inventory tools).
# PyInstaller only writes this on Windows; it is None elsewhere.
def _windows_version_resource(version: str):
    from PyInstaller.utils.win32 import versioninfo as vi

    parts = [int(piece) for piece in version.split(".") if piece.isdigit()]
    numeric = tuple((parts + [0, 0, 0, 0])[:4])
    return vi.VSVersionInfo(
        ffi=vi.FixedFileInfo(filevers=numeric, prodvers=numeric),
        kids=[
            vi.StringFileInfo([
                vi.StringTable("040904B0", [
                    vi.StringStruct("CompanyName", "EMBL Imaging Centre"),
                    vi.StringStruct(
                        "FileDescription", "MINFLUX Viewer — MINFLUX nanoscopy data viewer"
                    ),
                    vi.StringStruct("FileVersion", version),
                    vi.StringStruct("InternalName", "minflux_viewer"),
                    vi.StringStruct("LegalCopyright", "MIT License"),
                    vi.StringStruct("OriginalFilename", "minflux_viewer.exe"),
                    vi.StringStruct("ProductName", "MINFLUX Viewer"),
                    vi.StringStruct("ProductVersion", version),
                ]),
            ]),
            # 0x0409 = en-US, 1200 = Unicode; must match the 040904B0 table above.
            vi.VarFileInfo([vi.VarStruct("Translation", [0x0409, 1200])]),
        ],
    )


EXE_VERSION_INFO = (
    _windows_version_resource(VERSION) if sys.platform == "win32" else None
)

# psutil ships a per-OS backend; name the right one so static analysis finds it.
PSUTIL_BACKEND = {"win32": "psutil._pswindows",
                  "darwin": "psutil._psosx"}.get(sys.platform, "psutil._pslinux")

# Icons: use a native .ico on Windows so PyInstaller does not need Pillow for
# build-time PNG conversion; a macOS .app wants .icns (optional).
EXE_ICON = str(ROOT / "resources" / "icons" / "minflux_viewer_logo.ico") \
    if sys.platform == "win32" else None
_ICNS = ROOT / "resources" / "icons" / "minflux_viewer_logo.icns"
MAC_ICON = str(_ICNS) if _ICNS.exists() else None

# UPX shrinks the Windows build, but on macOS it corrupts Mach-O binaries — a
# UPX-compressed libpython fails to load at boot with
# "PYI-xxxxx:ERROR: failed to load python shared library" — so disable it there.
USE_UPX = sys.platform != "darwin"

# ---------------------------------------------------------------------------
# Data files to bundle
# ---------------------------------------------------------------------------
datas = [
    (str(ROOT / "scripts" / "process_folder_template.py"), "scripts"),
    # Application resources (icons, UI files)
    (str(ROOT / "resources"), "resources"),
    # pip must remain an ordinary on-disk package, never a frozen hidden import.
    (str(ROOT / "resources" / "pip"), "resources/pip"),
] + collect_data_files("minflux_viewer.plugins.hlyb_pair_analysis")

# ---------------------------------------------------------------------------
# Hidden imports that PyInstaller's static analysis misses
# ---------------------------------------------------------------------------
# External scripts and plugins may import standard-library modules that this
# application never imports itself. PyInstaller would otherwise omit them from
# the frozen interpreter (observed for logging.handlers, html.parser,
# configparser and tomllib). Include every stdlib top-level module and recurse
# through every stdlib package; the excludes below still remove explicitly
# unwanted development/UI packages such as test and tkinter.
#
# Two filters, both only to keep the build log readable — neither changes what
# ships. Tk is in ``excludes`` below (this is a Qt application and never needs
# it), and listing it here too makes PyInstaller report a conflict; and roughly
# a dozen POSIX-only names have no spec on Windows, each of which would be
# reported as a missing hidden import.
_STDLIB_SKIP = {"tkinter", "turtle", "turtledemo", "idlelib"}
stdlib_hidden_imports = set()
for stdlib_name in sorted(sys.stdlib_module_names):
    if stdlib_name in _STDLIB_SKIP:
        continue
    try:
        spec = importlib.util.find_spec(stdlib_name)
    except (ImportError, ValueError, AttributeError):
        continue                      # unimportable on this platform
    if spec is None:
        continue                      # e.g. fcntl/termios/pwd on Windows
    stdlib_hidden_imports.add(stdlib_name)
    if spec.submodule_search_locations is not None:
        stdlib_hidden_imports.update(collect_submodules(stdlib_name))

# The public facade imports its namespace modules from strings so plugins can
# receive one stable object without importing implementation packages. Static
# analysis cannot see those imports; every published namespace must ship.
api_hidden_imports = set(collect_submodules("minflux_viewer.api"))

hidden_imports = sorted(stdlib_hidden_imports | api_hidden_imports | {
    # scipy — submodules loaded dynamically
    "scipy._lib.array_api_compat",
    "scipy._lib.array_api_compat.numpy",
    "scipy._lib.array_api_compat.numpy.fft",
    "scipy.ndimage._nd_image",
    "scipy.special._ufuncs_cxx",
    "scipy.linalg.cython_blas",
    "scipy.linalg.cython_lapack",
    # h5py
    "h5py._errors",
    "h5py.defs",
    "h5py.utils",
    "h5py.h5ac",
    "h5py._proxy",
    # zarr
    "zarr",
    "zarr.storage",
    # tifffile
    "tifffile",
    # openpyxl
    "openpyxl",
    "openpyxl.cell._writer",
    # msr-reader (pure-Python OBF/.msr reader)
    "msr_reader",
    "msr_reader.obffile",
    # roifile
    "roifile",
    # psutil per-OS backend (Windows/macOS/Linux)
    PSUTIL_BACKEND,
    # minflux_viewer plugins (loaded at runtime via importlib)
    "minflux_viewer.plugins.msr_reader",
    "minflux_viewer.plugins.paraview",
    "minflux_viewer.plugins.generate_method_text",
})

# PyOpenGL selects its Linux backend dynamically from the display session.
# The standard hook includes GLX, but Wayland sessions also need EGL.
if sys.platform.startswith("linux"):
    hidden_imports = sorted(set(hidden_imports) | {
        "OpenGL.platform.egl",
        "OpenGL.platform.glx",
    })

# ---------------------------------------------------------------------------
# Modules to deliberately exclude (keeps the bundle smaller)
# ---------------------------------------------------------------------------
excludes = [
    # tkinter — Qt app, never needs Tk
    "tkinter",
    # Testing / dev tools — not needed at runtime
    "test",
    "tests",
    "pytest",
    "mypy",
    "ruff",
    # Heavy optional packages not used by this application
    "IPython",
    "notebook",
    "jupyter",
    "cv2",
    # Matplotlib is deliberately not part of the application.  PyQtGraph has
    # optional discovery/import paths for it, so exclude it and its otherwise
    # unused dependency chain to keep stale build environments from bundling it.
    "matplotlib",
    "mpl_toolkits",
    "pylab",
    "contourpy",
    "cycler",
    "fontTools",
    "kiwisolver",
    "PIL",
    "pyparsing",
    "dateutil",
    "six",
    # NOTE: do NOT exclude stdlib modules (email, http, ipaddress, etc.).
    # Many are imported indirectly through the stdlib chain at boot time
    # (e.g. urllib.parse imports ipaddress; pathlib imports urllib.parse).
    # Excluding them causes ModuleNotFoundError in PyInstaller runtime hooks.
    # The hidden-import collection above intentionally ships the complete
    # stdlib so external scripts/plugins can rely on normal Python behaviour.
]

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
@contextmanager
def build_binary_search_path():
    """Prevent unrelated tools on PATH from supplying incompatible native DLLs.

    Windows Qt uses the operating system's ICU. A different ICU on PATH can
    resolve during freezing even though the Windows loader would select the
    system copy in a source run. Scope lookup to this Python, its Qt wheel and
    Windows; restore the caller's environment even if Analysis fails.
    """
    if sys.platform != "win32":
        yield
        return
    previous = os.environ.get("PATH")
    qt_package = importlib.util.find_spec("PyQt6")
    qt_bin = Path(qt_package.origin).parent / "Qt6" / "bin"
    windows = Path(os.environ["SystemRoot"])
    paths = [qt_bin, Path(sys.executable).parent, Path(sys.prefix),
             Path(sys.base_prefix), Path(sys.base_prefix) / "DLLs",
             windows / "System32", windows]
    os.environ["PATH"] = os.pathsep.join(dict.fromkeys(str(path) for path in paths))
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = previous


with build_binary_search_path():
    a = Analysis(
        [str(ROOT / "run_app.py")],
        pathex=[str(ROOT)],
        binaries=[],
        datas=datas,
        hiddenimports=hidden_imports,
        hookspath=[],
        hooksconfig={},
        runtime_hooks=[],
        excludes=excludes,
        noarchive=False,
        optimize=1,
    )

# ---------------------------------------------------------------------------
# PYZ archive
# ---------------------------------------------------------------------------
pyz = PYZ(a.pure)

# ---------------------------------------------------------------------------
# EXE (one-directory mode — fast startup, easy to redistribute)
# ---------------------------------------------------------------------------
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="minflux_viewer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=USE_UPX,
    console=False,          # no console window (GUI app)
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=EXE_ICON,
    version=EXE_VERSION_INFO,
)

# ---------------------------------------------------------------------------
# COLLECT — assemble the dist\minflux_viewer\ folder
# ---------------------------------------------------------------------------
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=USE_UPX,
    upx_exclude=[],
    name="minflux_viewer",
)

# ---------------------------------------------------------------------------
# macOS — wrap the one-folder build into a clickable .app bundle
# (Windows/Linux ship the COLLECT folder as-is.)
# ---------------------------------------------------------------------------
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="MINFLUX Data Viewer.app",
        icon=MAC_ICON,
        bundle_identifier="eu.embl.ic.minflux-viewer",
        version=VERSION,
        info_plist={
            "CFBundleName": "MINFLUX Data Viewer",
            "CFBundleDisplayName": "MINFLUX Data Viewer",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": False,
        },
    )
