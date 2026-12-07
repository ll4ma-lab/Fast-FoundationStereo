"""Load the released Fast-FoundationStereo checkpoints.

The checkpoints are whole pickled models (not state dicts) that reference the upstream
top-level module names ``core.*``, ``foundation_stereo_ori.*`` and ``Utils``. This module
remaps those names to this package while unpickling, so the original files load unchanged.
"""
import pickle
import types
from pathlib import Path
from typing import Union

_MODULE_RENAMES = (
    ("foundation_stereo_ori", "fast_foundation_stereo.core"),
    ("core", "fast_foundation_stereo.core"),
    ("Utils", "fast_foundation_stereo.Utils"),
)


def remap_module_name(module: str) -> str:
    """Map an upstream module path (e.g. ``core.submodule``) to its packaged path."""
    for old, new in _MODULE_RENAMES:
        if module == old or module.startswith(old + "."):
            return new + module[len(old):]
    return module


class _RemappingUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(remap_module_name(module), name)


def _load(file, **kwargs):
    return _RemappingUnpickler(file, **kwargs).load()


# torch.load(pickle_module=...) needs an object with ``Unpickler`` and ``load``.
remapping_pickle = types.ModuleType("fast_foundation_stereo_remapping_pickle")
remapping_pickle.Unpickler = _RemappingUnpickler
remapping_pickle.load = _load
remapping_pickle.__dict__.update({k: getattr(pickle, k) for k in ("dump", "dumps", "loads", "HIGHEST_PROTOCOL")})


def load_model(path: Union[str, Path], map_location="cpu"):
    """Load a released checkpoint (e.g. ``23-36-37/model_best_bp2_serialize.pth``).

    Returns the ``FastFoundationStereo`` module in eval mode. Settings such as
    ``model.args.valid_iters`` and ``model.args.max_disp`` can be changed afterwards.
    Only load checkpoints you trust: this unpickles arbitrary objects.
    """
    import torch

    from .core import foundation_stereo  # noqa: F401  (registers classes and aliases)

    model = torch.load(str(path), map_location=map_location, weights_only=False, pickle_module=remapping_pickle)
    return model.eval()
