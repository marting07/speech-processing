"""Compatibility alias for experiments.splits."""
import sys

from experiments import splits as _module

sys.modules[__name__] = _module
