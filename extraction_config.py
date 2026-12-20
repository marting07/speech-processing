"""Compatibility alias for speech_processing.recognition.extraction."""
import sys

from speech_processing.recognition import extraction as _module

sys.modules[__name__] = _module
