"""Load the native depth encoder without unrelated eager encoder exports.

InternNav's encoder initializer imports LongCLIP, gym and other encoders that
NavDP does not use. Install only a package namespace at that exact boundary;
all DepthAnything modules and computations still execute from pinned source.
"""
import hashlib
import importlib.machinery
import importlib.util
from pathlib import Path
import sys


def prepare_depth_encoder_namespace(source):
    directory = Path(source).resolve() / 'internnav/model/encoder'
    initializer = directory / '__init__.py'
    expected = '29cde8883a196cadcdd7d01d3748419f0496f789c782df298e57e23dd5306439'
    if hashlib.sha256(initializer.read_bytes()).hexdigest() != expected:
        raise ValueError('InternNav encoder initializer changed; inspect pinned source')
    name = 'internnav.model.encoder'
    if name in sys.modules:
        if list(sys.modules[name].__path__) != [str(directory)]:
            raise ValueError('Another InternNav encoder source is already loaded')
        return
    spec = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    spec.submodule_search_locations = [str(directory)]
    sys.modules[name] = importlib.util.module_from_spec(spec)
