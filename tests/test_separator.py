from slurpee.separator import pick_dry, resolve_model


def test_resolve_model_aliases_and_passthrough():
    assert resolve_model("roformer", "dereverb") == "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
    assert resolve_model("uvr", "deecho") == "UVR-De-Echo-Normal.pth"
    assert resolve_model("Reverb_HQ_By_FoxJoy.onnx", "dereverb") == "Reverb_HQ_By_FoxJoy.onnx"


def test_pick_dry_chooses_the_clean_stem():
    files = ["source_(No Dry)_m.wav", "source_(Dry)_m.wav"]
    assert pick_dry(files) == "source_(Dry)_m.wav"
    assert pick_dry(["s_(Reverb)_x.wav", "s_(No Reverb)_x.wav"]) == "s_(No Reverb)_x.wav"
    assert pick_dry(["s_(noreverb)_x.wav", "s_(reverb)_x.wav"]) == "s_(noreverb)_x.wav"
    assert pick_dry(["s_(Echo)_x.wav", "s_(No Echo)_x.wav"]) == "s_(No Echo)_x.wav"
