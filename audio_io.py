"""Compatibility alias for speech_processing.data.audio."""
import sys

from speech_processing.data import audio as _module

sys.modules[__name__] = _module
