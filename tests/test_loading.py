"""The released checkpoints reference upstream module names; check they map to the package."""

import io

import pytest

import fast_foundation_stereo.core.utils as target
from fast_foundation_stereo.loading import remap_module_name, remapping_pickle


@pytest.mark.parametrize(
    "old, new",
    [
        ("core", "fast_foundation_stereo.core"),
        ("core.submodule", "fast_foundation_stereo.core.submodule"),
        ("foundation_stereo_ori.extractor", "fast_foundation_stereo.core.extractor"),
        ("Utils", "fast_foundation_stereo.Utils"),
        ("numpy.core.multiarray", "numpy.core.multiarray"),
        ("corelib", "corelib"),
    ],
)
def test_remap_module_name(old, new):
    assert remap_module_name(old) == new


@pytest.mark.parametrize("module", ["core.utils", "foundation_stereo_ori.utils"])
def test_unpickler_resolves_upstream_names(module, monkeypatch):
    class Marker:
        pass

    monkeypatch.setattr(target, "Marker", Marker, raising=False)
    data = f"c{module}\nMarker\n.".encode()  # a GLOBAL opcode as written by upstream
    assert remapping_pickle.load(io.BytesIO(data)) is Marker
