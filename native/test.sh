#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ln -s "$(command -v ffmpeg)" "$tmp/ffmpeg"
ffmpeg -v error -f lavfi -i sine=frequency=440:duration=4 "$tmp/test tone.wav"
run()
{
    env -i PATH="$tmp" build/schlurpee "$@"
}
run notes "$tmp/test tone.wav" "${PITCH_MODEL:?}" > "$tmp/notes.csv"
awk -F, 'NR==2 && $1<0.1 && $2>3.9 && $3==69 && $4>0 {ok=1} END{exit !ok}' "$tmp/notes.csv"
run midi "$tmp/test tone.wav" "$PITCH_MODEL" > "$tmp/raw.mid"
test "$(head -c 4 "$tmp/raw.mid")" = MThd
test "$(tail -c 3 "$tmp/raw.mid" | od -An -tx1 | tr -d ' ')" = ff2f00
if run midi "$tmp/missing" "$PITCH_MODEL" > "$tmp/bad.mid" 2>/dev/null; then exit 1; fi
test ! -s "$tmp/bad.mid"
if [ -n "${WHISPER_MODEL:-}" ]; then
    ln -s "$(command -v whisper-cli)" "$tmp/whisper-cli"
    run transcribe "$tmp/test tone.wav" "$WHISPER_MODEL" "$tmp/transcript"
    test -s "$tmp/transcript.json"
    test -f "$tmp/transcript.srt"
    test -f "$tmp/transcript.txt"
fi
