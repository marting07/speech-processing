"""Compatibility alias for speech_processing.data.mswc."""
import sys

from speech_processing.data import mswc as _module

sys.modules[__name__] = _module
