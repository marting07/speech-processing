"""Compatibility alias for speech_processing.recognition.proximity."""
import sys

from speech_processing.recognition import proximity as _module

sys.modules[__name__] = _module
