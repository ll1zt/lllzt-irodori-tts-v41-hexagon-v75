# Speaker Embeddings

Place speaker embedding files here (`.speaker.safetensors`, `.npz`, or `.pt`). Personal embeddings are excluded from the repository.

- **Recommended (`S_SPK=16`)**: `.speaker.safetensors` or `.pt` (`[16, 768]` or `[192, 768]`, sliced to `16`).
- **30s Reference (`S_SPK=192`)**: `.npz` containing `speaker_embedding` or `speaker_state` (requires `dit_rf_*_s192_fp16_v75.bin`).
