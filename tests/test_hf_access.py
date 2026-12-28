from slurpee.workers.hf_access import access_problems


def test_no_token_asks_for_login():
    msg = access_problems(["pyannote/x"], token=None, allowed=lambda repo: True, login="hf auth login")
    assert "hf auth login" in msg


def test_lists_every_repo_whose_license_is_not_accepted():
    msg = access_problems(["ok/repo", "pyannote/a", "pyannote/b"], token="t", allowed=lambda repo: repo == "ok/repo", login="x")
    assert "https://huggingface.co/pyannote/a" in msg and "https://huggingface.co/pyannote/b" in msg
    assert "ok/repo" not in msg


def test_all_good_is_none():
    assert access_problems(["ok/repo"], token="t", allowed=lambda repo: True, login="x") is None
