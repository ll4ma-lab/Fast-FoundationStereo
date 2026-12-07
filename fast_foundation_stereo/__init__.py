"""Fast-FoundationStereo (ll4ma-lab fork, packaged).

The model code lives in ``fast_foundation_stereo.core`` (upstream ``core/``) and the helpers in
``fast_foundation_stereo.Utils`` (upstream ``Utils.py``). Use :func:`load_model` to load the
released checkpoints, which were pickled with the upstream module names.
"""
from .loading import load_model, remap_module_name

__all__ = ["load_model", "remap_module_name"]
