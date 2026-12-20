"""Shared analysis settings and Bark limits for the original desktop profile."""

# Defaults aligned with Camarena's notes/presentation:
# 30 ms frames, 10 ms hop, Hamming window, Fs=8 kHz and MFCC with M=15.
DEFAULT_FS = 8000
DEFAULT_FRAME_MS = 30.0
DEFAULT_HOP_MS = 10.0
DEFAULT_MEL_FILTERS = 15
DEFAULT_MEL_FMIN_HZ = 80.0
DEFAULT_MEL_FMAX_HZ = 4000.0
DEFAULT_PRE_EMPHASIS = 0.97
DEFAULT_LPC_ORDER = 12
DEFAULT_WAVELET_MIN_SCALE = 6
DEFAULT_WAVELET_MAX_SCALE = 24

# Bark critical bands 1..16 from the notes (band 0 is excluded).
BARK_BAND_LIMITS_HZ = [
    (100, 200),
    (200, 300),
    (300, 400),
    (400, 510),
    (510, 630),
    (630, 770),
    (770, 920),
    (920, 1080),
    (1080, 1270),
    (1270, 1480),
    (1480, 1720),
    (1720, 2000),
    (2000, 2320),
    (2320, 2700),
    (2700, 3150),
    (3150, 3700),
]
