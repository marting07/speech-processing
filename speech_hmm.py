"""Compatibility alias for speech_processing.recognition.hmm."""
import sys

from speech_processing.recognition import hmm as _module

sys.modules[__name__] = _module
