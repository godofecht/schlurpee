"""Check Hugging Face login and gated-model licenses before loading anything heavy.
Imported by workers (huggingface_hub only inside require) and by tests."""
import sys
from pathlib import Path


def access_problems(repos, token, allowed, login):
    if not token:
        return (f"these models need a Hugging Face account. Log in once with:\n  {login}\n"
                "then accept the license on each model page:\n" + "\n".join(f"  https://huggingface.co/{r}" for r in repos))
    missing = [r for r in repos if not allowed(r)]
    if missing:
        return ("your Hugging Face account has not accepted the license for:\n"
                + "\n".join(f"  https://huggingface.co/{r}" for r in missing)
                + "\nOpen each page while logged in, accept, and run slurpee again.")
    return None


def require(repos):
    from huggingface_hub import auth_check, get_token
    from huggingface_hub.errors import GatedRepoError

    def allowed(repo):
        try:
            auth_check(repo)
            return True
        except GatedRepoError:
            return False

    msg = access_problems(repos, get_token(), allowed, f"{Path(sys.executable).parent / 'hf'} auth login")
    if msg:
        print(f"slurpee: {msg}", file=sys.stderr)
        sys.exit(3)
