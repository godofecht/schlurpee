from slurpee import envs


def test_ensure_env_installs_once(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURPEE_HOME", str(tmp_path))
    calls = []

    def fake_run(cmd, check):
        calls.append(cmd)
        if cmd[1] == "venv":
            py = tmp_path / "envs" / "music" / "bin" / "python"
            py.parent.mkdir(parents=True, exist_ok=True)
            py.touch()

    monkeypatch.setattr(envs.subprocess, "run", fake_run)
    py = envs.ensure_env("music")
    assert py == tmp_path / "envs" / "music" / "bin" / "python"
    assert [c[1] for c in calls] == ["venv", "pip"]
    assert "basic-pitch[onnx]==0.4.0" in calls[1]

    calls.clear()
    envs.ensure_env("music")
    assert calls == []


def test_ensure_env_reinstalls_when_spec_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURPEE_HOME", str(tmp_path))
    calls = []
    monkeypatch.setattr(envs.subprocess, "run", lambda cmd, check: calls.append(cmd))
    envs.ensure_env("whisper")
    monkeypatch.setitem(envs.ENVS, "whisper", {"python": "3.11", "packages": ["faster-whisper==9.9"]})
    calls.clear()
    envs.ensure_env("whisper")
    assert any("faster-whisper==9.9" in c for c in calls)
