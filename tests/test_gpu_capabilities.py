"""Startup GPU probe: free-memory queries must give the driver a buffer it can fill.

``GL_ATI_meminfo``'s ``VBO_FREE_MEMORY_ATI`` (0x87FB) returns four integers,
but PyOpenGL 3.1.10 sizes its own output array for one. Letting PyOpenGL
allocate the output made the driver write 12 bytes past it, which surfaced as
heap corruption when the interpreter exited. A fake ``gl`` module stands in
for PyOpenGL here: no Qt, no OpenGL context.
"""

from __future__ import annotations

import numpy as np

from minflux_viewer.ui.common.gpu_capabilities import _free_gpu_memory_bytes

VBO_FREE_MEMORY_ATI = 0x87FB
CURRENT_AVAILABLE_VIDMEM_NVX = 0x9049


class _FakeGL:
    """Record ``glGetIntegerv`` calls and write what a real driver writes."""

    GL_EXTENSIONS = 0x1F03

    def __init__(self, extensions: str, *, ati=(0, 0, 0, 0), nvx: int = 0) -> None:
        self._extensions = extensions.encode()
        self._ati = tuple(ati)
        self._nvx = int(nvx)
        self.calls: list[tuple[int, object]] = []

    def glGetString(self, name):
        assert name == self.GL_EXTENSIONS
        return self._extensions

    def glGetIntegerv(self, pname, data=None):
        self.calls.append((pname, data))
        if pname == CURRENT_AVAILABLE_VIDMEM_NVX:
            return np.int32(self._nvx)  # one integer: PyOpenGL's own sizing is right
        if pname == VBO_FREE_MEMORY_ATI:
            if data is None:
                # PyOpenGL would allocate ONE element; the driver writes four.
                return np.array(self._ati[:1], dtype=np.int32)
            data[:4] = self._ati  # a buffer shorter than four raises here
            return data
        raise AssertionError(f"unexpected glGetIntegerv({pname:#x})")


def test_ati_meminfo_query_gets_a_four_integer_buffer():
    gl = _FakeGL("GL_ARB_vertex_buffer_object GL_ATI_meminfo", ati=(5000, 4000, 3000, 2000))

    free = _free_gpu_memory_bytes(gl)

    assert len(gl.calls) == 1
    pname, buffer = gl.calls[0]
    assert pname == VBO_FREE_MEMORY_ATI
    assert buffer is not None, "PyOpenGL sizes this output for one integer; pass our own"
    out = np.asarray(buffer)
    assert out.size >= 4
    assert out.dtype.kind == "i" and out.dtype.itemsize == 4  # GLint
    # The first of the four values is the total free memory, in KiB.
    assert free == 5000 * 1024


def test_nvx_is_preferred_and_reads_a_single_integer():
    gl = _FakeGL("GL_NVX_gpu_memory_info GL_ATI_meminfo", ati=(5000, 0, 0, 0), nvx=8000)

    assert _free_gpu_memory_bytes(gl) == 8000 * 1024
    assert [pname for pname, _ in gl.calls] == [CURRENT_AVAILABLE_VIDMEM_NVX]


def test_nvx_reporting_nothing_falls_back_to_the_ati_buffer():
    gl = _FakeGL("GL_NVX_gpu_memory_info GL_ATI_meminfo", ati=(5000, 0, 0, 0), nvx=0)

    assert _free_gpu_memory_bytes(gl) == 5000 * 1024
    pname, buffer = gl.calls[-1]
    assert pname == VBO_FREE_MEMORY_ATI
    assert buffer is not None and np.asarray(buffer).size >= 4


def test_no_memory_extension_or_zero_free_reports_unknown():
    plain = _FakeGL("GL_ARB_vertex_buffer_object")
    assert _free_gpu_memory_bytes(plain) is None
    assert plain.calls == []

    empty = _FakeGL("GL_ATI_meminfo", ati=(0, 0, 0, 0))
    assert _free_gpu_memory_bytes(empty) is None
