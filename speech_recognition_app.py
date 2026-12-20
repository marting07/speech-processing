"""Compatibility alias for speech_processing.app.window."""
import sys

from speech_processing.app import window as _module

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
