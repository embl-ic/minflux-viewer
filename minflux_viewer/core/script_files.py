"""Python source files and advisory script identification, without execution."""

from __future__ import annotations

import ast
import contextlib
import io
import os
import tokenize
from pathlib import Path

from .file_transactions import make_staging_directory, replace_file

SCRIPT_MARKER = "# minflux-viewer: script"
MACRO_MARKER = "# minflux-viewer: macro"


def script_marker(source: str) -> str | None:
    """Return an actual header comment, excluding strings and inline comments."""
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.start[0] > 5:
                break
            if (token.type == tokenize.COMMENT
                    and not token.line[:token.start[1]].strip()
                    and token.string in {SCRIPT_MARKER, MACRO_MARKER}):
                return token.string
    except (tokenize.TokenError, IndentationError):
        # A document under editing can still have a recognizable header.
        return None
    return None


def script_kind(source: str) -> str:
    """Identify explicit markers/API references; syntax errors stay uncertain.

    This is an editor hint, not a sandbox or proof of runtime compatibility.
    Strings and ordinary comments mentioning the API do not classify a script.
    """
    if script_marker(source):
        return "MINFLUX Viewer Python"
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return "Python (type undetermined)"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] in {"mfv", "minflux_viewer"}
                   for alias in node.names):
                return "MINFLUX Viewer Python"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in {"mfv", "minflux_viewer"}:
                return "MINFLUX Viewer Python"
        elif isinstance(node, ast.Name) and node.id == "mfv":
            return "MINFLUX Viewer Python"
    return "Generic Python"


def read_script(path: Path) -> tuple[str, str]:
    """Read using Python's encoding declaration/BOM rules, without compiling."""
    with tokenize.open(path) as handle:
        return handle.read(), handle.encoding


def write_script(path: Path, source: str, *, encoding: str = "utf-8") -> str:
    """Atomically replace source, honoring its current coding declaration.

    Encode before touching the destination. Preserve a UTF-8 BOM from an opened
    file unless the author explicitly changes to another source encoding.
    """
    detected, _ = tokenize.detect_encoding(io.BytesIO(source.encode("utf-8")).readline)
    if detected == "utf-8" and encoding == "utf-8-sig":
        detected = encoding
    data = source.encode(detected)
    # Follow a saved script's symlink while keeping its displayed/history path.
    if path.is_symlink():
        path = path.resolve()
    previous_mode = path.stat().st_mode if os.name != "nt" and path.exists() else None
    # Ordinary open() creation applies the process umask to 0666, and the folder
    # has its parent's rights. mkstemp's fixed 0600, or on Windows mkdtemp, would
    # make every newly published script owner-only.
    stage = make_staging_directory(path.parent, f".{path.name}.")
    temporary = stage / path.name
    try:
        with temporary.open("xb") as handle:
            handle.write(data)
        if previous_mode is not None:
            temporary.chmod(previous_mode)
        replace_file(temporary, path)
    finally:
        # Best effort, and never TemporaryDirectory: on Python 3.10 its cleanup
        # recurses until RecursionError when removal is denied, whatever
        # ignore_cleanup_errors says. A denied removal must neither turn a
        # completed save into a failure nor replace a genuine write error.
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        with contextlib.suppress(OSError):
            os.rmdir(stage)
    return detected
