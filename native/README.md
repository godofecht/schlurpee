# Native executable

Build on little-endian Linux with a Flow checkout, C compiler, FFmpeg and ONNX Runtime. Use the ONNX Runtime C distribution with its shared library symlinks intact. The binary uses no Python interpreter, packages or bindings. It is separate from the hybrid entry point.

~~~sh
export FLOW_ROOT=../flow
export ORT_INCLUDE=/opt/onnxruntime/include
export ORT_LIB=/opt/onnxruntime/lib/libonnxruntime.so
export PITCH_MODEL=/models/nmp.onnx
sh native/build.sh
sh native/test.sh
build/schlurpee notes input.wav "$PITCH_MODEL" > notes.csv
build/schlurpee midi input.wav "$PITCH_MODEL" > raw.mid
~~~

Use the [Basic Pitch 0.4.0 model](https://github.com/spotify/basic-pitch/tree/v0.4.0/basic_pitch/saved_models/icassp_2022). FFmpeg streams mono 22050 Hz audio. Flow schedules 43844-sample windows, removes overlapping predictions, tracks 88 voices and encodes a format 0 MIDI file. The C host handles process and file I/O, ONNX Runtime, event buffering and sorting. CSV rows are emitted in note-end order. The decoder uses frame and onset thresholds with a seven-frame minimum. It does not duplicate upstream onset reconstruction, pitch bends or CQT cleanup.

For transcription put whisper.cpp's whisper-cli on PATH and supply a multilingual GGML checkpoint. Set WHISPER_MODEL to also exercise this path in the smoke test.

~~~sh
build/schlurpee transcribe input.wav /models/ggml-base.bin transcript
~~~

This writes whisper.cpp's TXT, SRT and JSON formats. The native CLI currently accepts these three subcommands only. It has no fallback to the hybrid pipeline. Weight files are supplied separately.
