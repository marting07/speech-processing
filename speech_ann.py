"""Compatibility alias for speech_processing.recognition.ann."""
import sys

from speech_processing.recognition import ann as _module

sys.modules[__name__] = _module
