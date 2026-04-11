from typing import ClassVar

from ..contracts import BackendCapabilities
from .base import StubBackend


class OpenClBackend(StubBackend):
    """Placeholder for a native OpenCL backend.

    Intended implementation: hand-written OpenCL kernels for rectification,
    semi-global matching, median/morphological filtering, and reprojection,
    submitted through a reusable command queue.
    """

    name: ClassVar[str] = 'opencl'
    reason: ClassVar[str] = 'native OpenCL backend not implemented'
    capabilities: ClassVar[BackendCapabilities] = BackendCapabilities(
        compute=False, presentation=False, stages=frozenset(),
        capture_layouts=frozenset(),
        notes=('native OpenCL backend not implemented',))
