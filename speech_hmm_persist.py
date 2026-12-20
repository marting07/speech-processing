"""Compatibility alias for speech_processing.recognition.persisted_hmm."""
import sys

from speech_processing.recognition import persisted_hmm as _module

sys.modules[__name__] = _module
