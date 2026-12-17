---
license: mit
language:
  - ja
tags:
  - text-to-speech
  - irodori-tts
  - qualcomm-qnn
  - hexagon-npu
  - sm8650
  - v75
---

# Irodori-TTS v4.1-Small — Hexagon V75 QNN Binaries

Precompiled Qualcomm QNN HTP context binaries of Irodori-TTS v4.1-Small targeting Snapdragon 8 Gen 3 (SM8650, `dsp_arch: v75`, QAIRT `2.53.0.261127`).

## Specs

- **Disk**: 1.41 GB (`models/`)
- **RAM**: ~2.09 GB `MemAvailable` delta loaded / ~2.16 GB active
- **Speed**: `mean RTF = 0.418` (14-step Sway + Alternating CFG)
- **Files (`models/`)**:
  - `modernbert_s64_fp16_v75.bin`, `text_proj_s64_fp16_v75.bin`, `cap_proj_s32_fp16_v75.bin`, `duration_pred_s64_fp16_v75.bin`: FP16 frontend & duration predictor
  - `dit_rf_ctx_kv_s16_fp16_v75.bin`, `dit_rf_ws_v3_s16_fp16_v75.bin`: 3-bucket weight-shared FP16 DiT (`s112` / `s160` / `s256`, `S_SPK=16`)
  - `dacvae_dec_t20_w8a16_v75.bin`: W8A16 `DACVAE T=20` waveform decoder
  - `modernbert_tokenizer.json`, `modernbert_tok_emb_fp16.npy`, `frontend_aux_consts.npz`: tokenizer and static frontend constants

Personal speaker embeddings are not included; supply your own `.speaker.safetensors`, `.npz`, or `.pt` embedding at inference time.

## SHA-256

```text
e195b5a5c3b718ce1af8aabac8cb1c643cf95d2d074f8374233385e62a01a73c  models/cap_proj_s32_fp16_v75.bin
ae390109cf4906df5c0a026d7094c61efafa92522359494704b260f1533cd5bb  models/dacvae_dec_t20_w8a16_v75.bin
ddca00dc5e5347a4070c18ec6adfe4b757662e07528923a4fe04c006472852f6  models/dit_rf_ctx_kv_s16_fp16_v75.bin
c668589f5b621c411d9ce1b299090a1109e2ab2381a37bc67544a0c9592deadb  models/dit_rf_ws_v3_s16_fp16_v75.bin
e795afd4b19d6c05adba6467b9753eaab9b31bc920fae1e405248616216de63e  models/duration_pred_s64_fp16_v75.bin
f9cd08e427edc5ac781c27a42ce0ca9833fa46aaa50ae40afe4c8f9e9709495d  models/frontend_aux_consts.npz
8cddd9f0f10d6d86228d88c81c7443792fcd3fc1a7a2ca315ca1f483ff240f08  models/modernbert_s64_fp16_v75.bin
4081bfe3e9fb23dc4fe3a808ac37564bb57b01a8492e5c4097456cd53be47dcc  models/modernbert_tok_emb_fp16.npy
6a0734cf21c802169defaffe719bc2ef12bb9d0be37e54b61ed27aa89394723d  models/modernbert_tokenizer.json
85ece96412b9f4b0e5973ff238341184308daba4b0753cba14473764fb5aef57  models/text_proj_s64_fp16_v75.bin
c19edf0d3fbf74f60932f6962dbb24439cfc63e05b3473602304deae15830102  runtime/qnn_worker_v3
```

## License

MIT License (upstream Irodori-TTS by Aratako; see `LICENSE`). Qualcomm QAIRT runtime libraries are not redistributed.
