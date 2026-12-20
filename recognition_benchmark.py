"""Compatibility alias for experiments.recognition_benchmark."""
import sys

from experiments import recognition_benchmark as _module

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
