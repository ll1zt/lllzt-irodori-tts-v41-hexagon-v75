# Irodori-TTS v4.1-Small on Hexagon V75 NPU

Standalone Qualcomm Hexagon V75 NPU inference runtime for Irodori-TTS v4.1-Small (Japanese TTS) on Snapdragon 8 Gen 3 (SM8650). Runs without PyTorch at runtime when using `.speaker.safetensors` or `.npz` speaker embeddings.

## Overview

- **Pipeline**: ModernBERT text encoder, text/caption projectors, duration predictor, 3-bucket weight-shared FP16 DiT (`s112` / `s160` / `s256`, `S_SPK=16`), and `DACVAE T=20 W8A16` decoder (`trim=1`, `xfade=1`).
- **Sampling**: Rectified Flow with Sway schedule and alternating CFG (`14` steps default; `--steps 16` for higher quality or `--steps 12` for faster synthesis).
- **IPC**: Persistent Bionic `qnn_worker_v3` using rpcmem/ION zero-copy buffers, ARMv8.2 `__fp16`, C-side KV copy, and dirty I/O bitmasks.

## Benchmarks (SM8650 / Hexagon V75, QAIRT 2.53.0.261127)

| Metric | Value |
| --- | --- |
| Disk (`models/`) | 1.41 GB (7 `.bin` + 3 frontend assets) |
| System RAM (`MemAvailable` delta) | 2.09 GB loaded / 2.16 GB active |
| Load Time | 1.43 s |
| Mean RTF | 0.418 (14 steps) / 0.393 (12 steps) |
| CPU Usage | ~1.7% of 1 core |

## Layout

```text
.
├── infer_tts_npu.py
├── runtime/
│   ├── qnn_worker_v3.c
│   └── build_worker.sh
├── scripts/
│   └── fetch_qairt_minimal.py
├── text_utils/
│   ├── text_normalization.py
│   └── token_split.py
├── models/
├── voices/
├── docs/MODEL_CARD_HF.md
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
python3 scripts/fetch_qairt_minimal.py ./qairt
QAIRT_DIR=./qairt ./runtime/build_worker.sh
```

Download precompiled binaries from Hugging Face (`lllzt/irodori-tts-v41-hexagon-v75`) and place a speaker embedding in `./voices/` (see `voices/README.md`):

```bash
hf download lllzt/irodori-tts-v41-hexagon-v75 --local-dir .
```

Then run:

```bash
python3 infer_tts_npu.py   --ref-embed ./voices/your_voice.speaker.safetensors   --text "こんにちは、今日はとてもいい天気ですね。"   --out out.wav
```

Override paths via `IRODORI_NPU_DIR` and `QAIRT_DIR` if needed.

## License

See `LICENSE`. Qualcomm QAIRT runtime libraries must be obtained separately from Qualcomm Software Center.
