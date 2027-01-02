"""Runs in the 'yourmt3' env. YourMT3+ multi-instrument transcription.
usage: yourmt3_worker.py in.wav out_dir repo_dir
Downloads code + one checkpoint from the HF Space mimbres/YourMT3 into repo_dir on first use."""
import csv
import os
import shutil
import sys
from pathlib import Path

src, out_dir, repo = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
EXP = "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _flow import execute
from _audio import segment_starts


def cached():
    return (repo / "amt/logs/2024" / EXP / "checkpoints/last.ckpt").exists()


def download(space):
    from huggingface_hub import snapshot_download

    print(f"yourmt3: downloading code + checkpoint (~540 MB) to {repo}", file=sys.stderr, flush=True)
    snapshot_download(space, repo_type="space", local_dir=repo,
                      allow_patterns=["model_helper.py", "amt/src/**", f"amt/logs/2024/{EXP}/**"])


def load(device):
    global np, sf, torch, torchaudio, slice_padded_array, merge_zipped_note_events_and_ties_to_notes, mix_notes, write_model_output_as_midi, model
    sys.path[:0] = [str(repo), str(repo / "amt/src")]
    os.chdir(repo)
    import numpy as np  # noqa: E402
    import soundfile as sf  # noqa: E402
    import torch  # noqa: E402
    import torchaudio  # noqa: E402
    from model_helper import load_model_checkpoint  # noqa: E402
    from utils.audio import slice_padded_array  # noqa: E402
    from utils.event2note import merge_zipped_note_events_and_ties_to_notes  # noqa: E402
    from utils.note2event import mix_notes  # noqa: E402
    from utils.utils import write_model_output_as_midi  # noqa: E402

    args = [f"{EXP}@last.ckpt", "-p", "2024", "-tk", "mc13_full_plus_256", "-dec", "multi-t5", "-nl", "26", "-enc", "perceiver-tf",
            "-sqr", "1", "-ff", "moe", "-wf", "4", "-nmoe", "8", "-kmoe", "2", "-act", "silu", "-epe", "rope", "-rp", "1",
            "-ac", "spec", "-hop", "300", "-atc", "1", "-pr", "32"]
    model = load_model_checkpoint(args=args, device=device)


def prepare():
    global seg, frames
    x, sr = sf.read(str(src), always_2d=True)
    a = torch.from_numpy(x.mean(1).astype(np.float32))[None]
    a = torchaudio.functional.resample(a, sr, model.audio_cfg["sample_rate"])
    frames = model.audio_cfg["input_frames"]
    seg = torch.from_numpy(slice_padded_array(a.numpy(), frames, frames).astype("float32")).unsqueeze(1)


def infer(batch):
    global tok, starts, per_ch
    with torch.no_grad():
        tok, _ = model.inference_file(bsz=batch, audio_segments=seg)
    starts = segment_starts(seg.shape[0], frames, model.audio_cfg["sample_rate"])
    per_ch = []
    return model.task_manager.num_decoding_channels


def decode(ch):
    z, _, _ = model.task_manager.detokenize_list_batches([t[:, ch, :] for t in tok], starts, return_events=True)
    n, _ = merge_zipped_note_events_and_ties_to_notes(z)
    per_ch.append(n)


def mix():
    global notes
    notes = mix_notes(per_ch)


def write(name):
    out_dir.mkdir(parents=True, exist_ok=True)
    write_model_output_as_midi(notes, str(out_dir), name, model.midi_output_inverse_vocab)
    shutil.move(out_dir / "model_output" / f"{name}.mid", out_dir / f"{name}.mid")
    shutil.rmtree(out_dir / "model_output", ignore_errors=True)


def events(filename):
    with open(out_dir / filename, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start", "end", "pitch", "velocity", "program", "is_drum"])
        for n in notes:
            w.writerow([f"{n.onset:.3f}", f"{n.offset:.3f}", n.pitch, n.velocity, n.program, int(n.is_drum)])
    progs = sorted({n.program for n in notes if not n.is_drum})
    print(f"yourmt3: {len(notes)} notes, programs {progs}, drums {sum(n.is_drum for n in notes)}", file=sys.stderr)


execute("yourmt3Worker", {
    "cached": cached,
    "download": download,
    "load": load,
    "prepare": prepare,
    "infer": infer,
    "decode": decode,
    "mix": mix,
    "write": write,
    "events": events,
})
