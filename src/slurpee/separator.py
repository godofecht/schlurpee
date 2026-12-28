"""Aliases and stem picking for audio-separator (UVR / Roformer) dereverb and de-echo models."""

import re

MODELS = {
    "dereverb": {
        "roformer": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
        "roformer-gentle": "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
        "roformer-echo": "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt",
        "uvr": "UVR-DeEcho-DeReverb.pth",
    },
    "deecho": {
        "uvr": "UVR-De-Echo-Normal.pth",
        "uvr-aggressive": "UVR-De-Echo-Aggressive.pth",
    },
}

DRY_STEMS = {"dry", "noreverb", "no reverb", "no echo", "noecho"}


def resolve_model(name, kind):
    return MODELS[kind].get(name, name)


def pick_dry(files):
    for f in files:
        stems = [s.lower() for s in re.findall(r"\(([^)]*)\)", str(f))]
        if any(s in DRY_STEMS for s in stems):
            return f
    raise ValueError(f"no dry stem among {files}")
