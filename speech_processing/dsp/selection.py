"""Feature dispatch for desktop parameters, not saved model profiles."""
from .features import compute_bark_band_energies, compute_lpc_features, compute_mfcc, compute_wavelet_features


def extract_selected(samples, fs, feature_type, params, *, mel_filters, mel_fmin_hz,
                     mel_fmax_hz, extraction_version=1):
    """Retain v1 for legacy callers; new dictionary writes explicitly request v2."""
    settings = dict(frame_ms=params["frame_ms"], hop_ms=params["hop_ms"],
                    pre_emphasis=params["pre_emphasis"])
    if feature_type == "mfcc":
        return compute_mfcc(
            samples, fs, extraction_version=extraction_version, num_filters=mel_filters,
            num_ceps=mel_filters, fmin=mel_fmin_hz, fmax=mel_fmax_hz, **settings,
        )
    if feature_type == "bark":
        return compute_bark_band_energies(samples, fs, **settings)
    if feature_type == "lpc":
        return compute_lpc_features(samples, fs, order=params["lpc_order"], **settings)
    return compute_wavelet_features(
        samples, fs, min_scale=params["wav_min"], max_scale=params["wav_max"], **settings
    )
