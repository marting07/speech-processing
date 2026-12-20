"""Compatibility alias for speech_processing.data.dataset."""
import sys

from speech_processing.data import dataset as _module

sys.modules[__name__] = _module
