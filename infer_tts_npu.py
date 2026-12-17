#!/usr/bin/env python3
import argparse, math, mmap, os, re, select, subprocess, sys, time, wave
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
from text_utils.text_normalization import normalize_text
from text_utils.token_split import RareTokenSplitter

BASE = str(REPO_DIR)
QAIRT = os.environ.get("QAIRT_DIR", str(REPO_DIR.parent / "qairt"))
S_TXT, S_CAP, S_SPK = 64, 32, 16
BUCKETS = (112, 160, 256)
BOS_ID, PAD_ID = 1, 3
FRAME_SAMPLES = 1920
SAMPLE_RATE = 48000


def get_timestep_embedding(t_val: float, dim: int = 512) -> np.ndarray:
    half = dim // 2
    freqs = 1000.0 * np.exp(-np.log(10000.0) * np.arange(half, dtype=np.float32) / half)
    args = np.float32(t_val) * freqs
    return np.concatenate([np.cos(args), np.sin(args)], axis=-1).astype(np.float32)[None, :]


def save_wav_48k(path: str, wav: np.ndarray):
    wav = np.clip(wav.astype(np.float32), -1.0, 1.0)
    pcm = (wav * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def split_japanese_sentences(text: str, max_chars: int = 42):
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    raw = [s.strip() for s in re.split(r"(?<=[。！？\n])", text) if s.strip()]
    chunks = []
    for sent in raw:
        if len(sent) <= max_chars:
            if chunks and len(chunks[-1]) + len(sent) <= max_chars and not chunks[-1].endswith(("。", "！", "？")):
                chunks[-1] += sent
            else:
                chunks.append(sent)
        else:
            subs = [p.strip() for p in re.split(r"(?<=[、，,])", sent) if p.strip()]
            buf = ""
            for part in subs:
                if buf and len(buf) + len(part) > max_chars:
                    chunks.append(buf)
                    buf = part
                else:
                    buf += part
            if buf:
                chunks.append(buf)
    return chunks


class QnnWorkerV3:
    def __init__(self, bins, shm_path="/dev/shm/qnn_irodori_v4.bin"):
        self.shm_path = shm_path
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{QAIRT}/lib/aarch64-android:/system/lib64:/vendor/lib64"
        env["ADSP_LIBRARY_PATH"] = (
            f"{QAIRT}/lib/hexagon-v75/unsigned;/vendor/dsp/cdsp;"
            "/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"
        )
        env["QNN_SHM_PATH"] = shm_path
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            [f"{BASE}/runtime/qnn_worker_v3", *bins],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env,
        )
        line = self.proc.stdout.readline().strip()
        if not line.startswith("READY SHM "):
            err = self.proc.stderr.read()
            raise RuntimeError(f"qnn_worker_v3 init failed: {line}\n{err}")
        self.init_ms = (time.perf_counter() - t0) * 1000.0
        parts = line.split()
        self.shm_size = int(parts[2])
        self.fd = os.open(shm_path, os.O_RDWR)
        self.mm = mmap.mmap(self.fd, self.shm_size)
        self.models = []
        for spec in parts[3:]:
            ins_s, outs_s = spec.split("|")
            ins = []
            for x in ins_s.split(","):
                if x:
                    off, ne = map(int, x.split(":"))
                    ins.append((off, ne, np.frombuffer(self.mm, dtype=np.float32, count=ne, offset=off)))
            outs = []
            for x in outs_s.split(","):
                if x:
                    off, ne = map(int, x.split(":"))
                    outs.append((off, ne, np.frombuffer(self.mm, dtype=np.float32, count=ne, offset=off)))
            self.models.append((ins, outs))

    def drain_stderr(self):
        lines = []
        while select.select([self.proc.stderr], [], [], 0.02)[0]:
            s = self.proc.stderr.readline()
            if not s: break
            lines.append(s.strip())
        return lines

    def copy_out_to_in(self, src_m, src_out, dst_m, dst_in):
        self.proc.stdin.write(f"COPY {src_m} {src_out} {dst_m} {dst_in}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        assert resp.startswith("OK "), f"COPY failed: {resp}"
        return float(resp.split()[1])

    def run(self, idx, inputs, in_mask=None, out_mask=None):
        ins, outs = self.models[idx]
        if in_mask is None:
            in_mask = (1 << len(ins)) - 1
        if out_mask is None:
            out_mask = (1 << len(outs)) - 1
        for i, (_, nelem, view) in enumerate(ins):
            if in_mask & (1 << i):
                arr = inputs[i]
                np.copyto(view, np.asarray(arr, dtype=np.float32).ravel(), casting="unsafe")
        self.proc.stdin.write(f"RUNM {idx} {in_mask:x} {out_mask:x}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        assert resp.startswith("OK "), f"RUNM {idx} failed: {resp}"
        ms = float(resp.split()[1])
        res = [view.copy() if (out_mask & (1 << i)) else None for i, (_, _, view) in enumerate(outs)]
        return res, ms

    def get_rss_mb(self):
        try:
            with open(f"/proc/{self.proc.pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
        except Exception:
            return -1.0
        return -1.0

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n"); self.proc.stdin.flush(); self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        self.models.clear()
        self.mm.close(); os.close(self.fd)


class IrodoriNPUV4:
    def __init__(self, dacvae_t_win: int = 20, s_spk: int | None = None):
        if s_spk is None:
            s_spk = 16
        self.s_spk = int(s_spk)
        self.tok = Tokenizer.from_file(f"{BASE}/models/modernbert_tokenizer.json")
        self.text_splitter = RareTokenSplitter(self.tok)
        self.tok_emb = np.load(f"{BASE}/models/modernbert_tok_emb_fp16.npy", mmap_mode="r")
        aux = np.load(f"{BASE}/models/frontend_aux_consts.npz")
        self.null_speaker = aux["null_speaker"].astype(np.float32)
        self.null_caption = aux["null_caption"].astype(np.float32)

        bins = [
            f"{BASE}/models/modernbert_s64_fp16_v75.bin",
            f"{BASE}/models/text_proj_s64_fp16_v75.bin",
            f"{BASE}/models/cap_proj_s32_fp16_v75.bin",
            f"{BASE}/models/duration_pred_s64_fp16_v75.bin",
            f"{BASE}/models/dit_rf_ctx_kv_s{self.s_spk}_fp16_v75.bin",
            f"{BASE}/models/dit_rf_ws_v3_s{self.s_spk}_fp16_v75.bin",
            f"{BASE}/models/dacvae_dec_t{dacvae_t_win}_w8a16_v75.bin",
        ]
        self.w = QnnWorkerV3(bins, shm_path=f"/dev/shm/qnn_irodori_v4_rf_s{self.s_spk}.bin")
        assert len(self.w.models) == 9, f"Expected 9 graphs, got {len(self.w.models)}"
        self.dacvae_t_win = dacvae_t_win
        self._spk_cache = None

    def encode_tokens(self, text: str, max_len: int, split_rare: bool = True):
        norm = normalize_text(text)
        raw_ids = self.text_splitter.encode(norm) if split_rare else self.tok.encode(norm, add_special_tokens=False).ids
        ids = ([BOS_ID] + raw_ids)[:max_len]
        valid = len(ids)
        padded = ids + [PAD_ID] * (max_len - valid)
        mask = np.zeros((1, max_len), dtype=bool)
        mask[0, :valid] = True
        return np.array(padded, dtype=np.int64), mask

    def load_speaker_embed(self, path: str):
        if path.endswith(".npz"):
            d = np.load(path)
            emb = (d["speaker_embedding"] if "speaker_embedding" in d else d["speaker_state"]).astype(np.float32)
        elif path.endswith(".safetensors"):
            from safetensors.numpy import load_file
            emb = load_file(path)["speaker_embedding"].astype(np.float32)
        else:
            import torch
            raw = torch.load(path, map_location="cpu", weights_only=False)
            emb = (raw["speaker_embedding"] if isinstance(raw, dict) and "speaker_embedding" in raw
                   else raw["speaker_state"] if isinstance(raw, dict) else raw).detach().float().numpy()
        if emb.ndim == 3 and emb.shape[0] == 1:
            emb = emb[0]
        n_tok = min(emb.shape[0], self.s_spk)
        speaker_state = np.zeros((1, self.s_spk, 768), dtype=np.float32)
        speaker_state[:, :n_tok, :] = emb[:n_tok, :]
        speaker_mask = np.zeros((1, self.s_spk), dtype=bool)
        speaker_mask[:, :n_tok] = True
        spk_vec = speaker_state[:, 0, :].copy()
        self._spk_cache = (speaker_state, speaker_mask, spk_vec)
        return speaker_state, speaker_mask, spk_vec, n_tok

    def decode_dacvae_ola(self, z_lat: np.ndarray, trim: int = 1, xfade: int = 1):
        T_total = z_lat.shape[1]
        T_win = self.dacvae_t_win
        hop = T_win - 2 * trim - xfade
        usable = T_win - 2 * trim
        xf_s = xfade * FRAME_SAMPLES
        fade_in = np.linspace(0.0, 1.0, xf_s, endpoint=False, dtype=np.float32)
        fade_out = 1.0 - fade_in

        n_chunks = max(1, math.ceil((T_total - usable) / hop) + 1) if T_total > usable else 1
        need_len = trim + (n_chunks - 1) * hop + T_win
        z_pad = np.concatenate([
            np.zeros((1, trim, 32), dtype=np.float32),
            z_lat.astype(np.float32),
            np.zeros((1, max(0, need_len - (trim + T_total)), 32), dtype=np.float32),
        ], axis=1)

        out = np.zeros(((n_chunks - 1) * hop + usable) * FRAME_SAMPLES, dtype=np.float32)
        total_ms = 0.0
        for ci in range(n_chunks):
            st = ci * hop
            chunk_in = np.ascontiguousarray(z_pad[:, st:st + T_win, :].transpose(0, 2, 1))
            (wav_c,), ms = self.w.run(8, [chunk_in])
            total_ms += ms
            core = wav_c[trim * FRAME_SAMPLES : (T_win - trim) * FRAME_SAMPLES]
            pos = ci * hop * FRAME_SAMPLES
            if ci == 0:
                out[pos:pos + len(core)] = core
            else:
                out[pos:pos + xf_s] = out[pos:pos + xf_s] * fade_out + core[:xf_s] * fade_in
                out[pos + xf_s:pos + len(core)] = core[xf_s:]
        return out[:T_total * FRAME_SAMPLES], total_ms, n_chunks

    def synthesize(
        self,
        text: str,
        caption: str | None = None,
        seed: int = 42,
        num_steps: int = 14,
        cfg_mode: str = "alternating",
        t_schedule: str = "sway",
        sway_coeff: float = -1.0,
        cfg_scale_text: float = 3.0,
        cfg_scale_speaker: float = 5.0,
        cfg_scale_caption: float = 4.0,
        cfg_min_t: float = 0.5,
        cfg_max_t: float = 1.0,
        dacvae_trim: int = 1,
        dacvae_xfade: int = 1,
    ):
        assert self._spk_cache is not None
        t_wall0 = time.perf_counter()
        speaker_state, speaker_mask, spk_vec = self._spk_cache


        txt_ids, txt_mask = self.encode_tokens(text, S_TXT, split_rare=True)
        txt_emb = self.tok_emb[txt_ids].astype(np.float32)[None, :, :]
        txt_bias = np.where(txt_mask, 0.0, -1e4).astype(np.float32)[:, None, None, :]
        txt_mask_f = txt_mask.astype(np.float32)[:, :, None]
        (mb_txt,), ms_mb_t = self.w.run(0, [txt_emb, txt_bias])
        (text_state,), ms_tp = self.w.run(1, [mb_txt.reshape(1, S_TXT, 768) * txt_mask_f, txt_mask_f])
        text_state = text_state.reshape(1, S_TXT, 512)
        fe_ms = ms_mb_t + ms_tp


        if caption is not None and caption.strip():
            cap_ids, cap_mask = self.encode_tokens(caption, S_CAP, split_rare=False)
            cap_ids64 = np.full(S_TXT, PAD_ID, dtype=np.int64); cap_ids64[:S_CAP] = cap_ids
            cap_mask64 = np.zeros((1, S_TXT), dtype=bool); cap_mask64[:, :S_CAP] = cap_mask
            cap_emb64 = self.tok_emb[cap_ids64].astype(np.float32)[None, :, :]
            cap_bias64 = np.where(cap_mask64, 0.0, -1e4).astype(np.float32)[:, None, None, :]
            cap_mask_f = cap_mask.astype(np.float32)[:, :, None]
            (mb_cap64,), ms_mb_c = self.w.run(0, [cap_emb64, cap_bias64])
            (caption_state,), ms_cp = self.w.run(2, [mb_cap64.reshape(1, S_TXT, 768)[:, :S_CAP, :] * cap_mask_f, cap_mask_f])
            caption_state = caption_state.reshape(1, S_CAP, 512)
            cap_vec = (caption_state * cap_mask_f).sum(axis=1) / np.maximum(cap_mask_f.sum(axis=1), 1.0)
            fe_ms += ms_mb_c + ms_cp
            has_caption = True
        else:
            caption_state = np.zeros((1, S_CAP, 512), dtype=np.float32)
            cap_mask = np.zeros((1, S_CAP), dtype=bool)
            cap_vec = self.null_caption[None, :]
            has_caption = False


        (tok_f,), ms_dp = self.w.run(3, [text_state, txt_mask.astype(np.float32), spk_vec, cap_vec])
        fe_ms += ms_dp
        num_frames = max(1, min(int(round(float(tok_f.sum()))), 256))


        _, ms_ctx = self.w.run(4, [text_state, speaker_state, caption_state], out_mask=0)


        if num_frames <= 112:
            s_lat, g_idx = 112, 5
        elif num_frames <= 160:
            s_lat, g_idx = 160, 6
        else:
            s_lat, g_idx = 256, 7
        copy_ms = self.w.copy_out_to_in(4, 0, g_idx, 2) + self.w.copy_out_to_in(4, 1, g_idx, 3)


        x0_real = np.random.default_rng(seed).standard_normal((1, num_frames, 32), dtype=np.float32)
        x_t = np.zeros((1, s_lat, 32), dtype=np.float32)
        x_t[:, :num_frames, :] = x0_real
        lat_mask = np.zeros((1, s_lat), dtype=bool); lat_mask[:, :num_frames] = True

        def make_bias(tm, sm, cm):
            fm = np.concatenate([lat_mask, tm, sm, cm], axis=1)
            return np.where(fm, 0.0, -1e4).astype(np.float32)[:, None, None, :]

        bias_cond = make_bias(txt_mask, speaker_mask, cap_mask)
        bias_no_txt = make_bias(np.zeros_like(txt_mask), speaker_mask, cap_mask)
        bias_no_spk = make_bias(txt_mask, np.zeros_like(speaker_mask), cap_mask)
        bias_no_cap = make_bias(txt_mask, speaker_mask, np.zeros_like(cap_mask))

        u = np.linspace(0.0, 1.0, num_steps + 1, dtype=np.float32)
        if t_schedule == "sway":
            u = np.clip(u + sway_coeff * (np.cos(0.5 * math.pi * u) + u - 1.0), 0.0, 1.0)
        sched = (1.0 - u) * 0.999

        MASK_COND = 0b10011
        MASK_BIAS_ONLY = 0b10000
        dit_ms = 0.0
        nfe = 0

        for step_i in range(num_steps):
            t_cur = float(sched[step_i])
            t_nxt = float(sched[step_i + 1])
            dt = t_cur - t_nxt
            t_emb = get_timestep_embedding(t_cur, 512)

            (v_c,), ms = self.w.run(g_idx, [x_t, t_emb, None, None, bias_cond], in_mask=MASK_COND)
            v_c = v_c.reshape(1, s_lat, 32); dit_ms += ms; nfe += 1

            in_cfg = (cfg_min_t <= t_cur <= cfg_max_t)
            if in_cfg:
                if cfg_mode == "independent":
                    v_pred = v_c.copy()
                    if cfg_scale_text > 0.0:
                        (vu,), ms = self.w.run(g_idx, [None, None, None, None, bias_no_txt], in_mask=MASK_BIAS_ONLY)
                        v_pred += cfg_scale_text * (v_c - vu.reshape(1, s_lat, 32)); dit_ms += ms; nfe += 1
                    if cfg_scale_speaker > 0.0:
                        (vu,), ms = self.w.run(g_idx, [None, None, None, None, bias_no_spk], in_mask=MASK_BIAS_ONLY)
                        v_pred += cfg_scale_speaker * (v_c - vu.reshape(1, s_lat, 32)); dit_ms += ms; nfe += 1
                    if has_caption and cfg_scale_caption > 0.0:
                        (vu,), ms = self.w.run(g_idx, [None, None, None, None, bias_no_cap], in_mask=MASK_BIAS_ONLY)
                        v_pred += cfg_scale_caption * (v_c - vu.reshape(1, s_lat, 32)); dit_ms += ms; nfe += 1
                elif cfg_mode == "alternating":

                    cycle = [("txt", bias_no_txt, cfg_scale_text), ("spk", bias_no_spk, cfg_scale_speaker)]
                    if has_caption and cfg_scale_caption > 0.0:
                        cycle.append(("cap", bias_no_cap, cfg_scale_caption))
                    _, b_u, sc = cycle[step_i % len(cycle)]
                    (vu,), ms = self.w.run(g_idx, [None, None, None, None, b_u], in_mask=MASK_BIAS_ONLY)
                    v_pred = v_c + sc * (v_c - vu.reshape(1, s_lat, 32)); dit_ms += ms; nfe += 1
                else:
                    v_pred = v_c
            else:
                v_pred = v_c

            x_t = x_t - dt * v_pred
            x_t[:, num_frames:, :] = 0.0

        z_out = x_t[:, :num_frames, :].copy()
        wav, dec_ms, n_chunks = self.decode_dacvae_ola(z_out, trim=dacvae_trim, xfade=dacvae_xfade)
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        audio_sec = len(wav) / SAMPLE_RATE
        return {
            "wav": wav, "z": z_out, "num_frames": num_frames, "bucket": s_lat,
            "audio_sec": audio_sec, "fe_ms": fe_ms, "ctx_ms": ms_ctx, "copy_ms": copy_ms,
            "dit_ms": dit_ms, "nfe": nfe, "dec_ms": dec_ms, "n_chunks": n_chunks,
            "wall_ms": wall_ms, "rtf": (wall_ms / 1000.0) / max(audio_sec, 1e-6),
        }

    def synthesize_long(
        self,
        text: str,
        max_chars: int = 42,
        pause_end_sec: float = 0.22,
        pause_comma_sec: float = 0.10,
        **kwargs,
    ):
        sents = split_japanese_sentences(text, max_chars=max_chars)
        if len(sents) <= 1:
            return self.synthesize(text, **kwargs)
        t0 = time.perf_counter()
        wavs = []
        tot_fe = tot_ctx = tot_copy = tot_dit = tot_dec = 0.0
        tot_nfe = tot_chunks = tot_frames = 0
        rms_win = int(0.02 * SAMPLE_RATE)
        for i, s in enumerate(sents):
            r = self.synthesize(s, **kwargs)
            w = r["wav"]
            tot_fe += r["fe_ms"]; tot_ctx += r["ctx_ms"]; tot_copy += r["copy_ms"]
            tot_dit += r["dit_ms"]; tot_dec += r["dec_ms"]
            tot_nfe += r["nfe"]; tot_chunks += r["n_chunks"]; tot_frames += r["num_frames"]
            if len(w) > rms_win * 4:
                frames = w[: (len(w) // rms_win) * rms_win].reshape(-1, rms_win)
                db = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-12)
                active = np.where(db > -45.0)[0]
                if len(active) > 0:
                    end_idx = min(len(w), (active[-1] + 1) * rms_win + int(0.18 * SAMPLE_RATE))
                    w = w[:end_idx]
            fade = min(int(0.01 * SAMPLE_RATE), len(w) // 4)
            if fade > 0:
                w = w.copy()
                w[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                w[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            wavs.append(w)
            if i < len(sents) - 1:
                p_sec = pause_end_sec if s.endswith(("。", "！", "？")) else pause_comma_sec
                wavs.append(np.zeros(int(p_sec * SAMPLE_RATE), dtype=np.float32))
        full_wav = np.concatenate(wavs)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        audio_sec = len(full_wav) / SAMPLE_RATE
        return {
            "wav": full_wav, "z": None, "num_frames": tot_frames, "bucket": -1,
            "num_sentences": len(sents), "audio_sec": audio_sec,
            "fe_ms": tot_fe, "ctx_ms": tot_ctx, "copy_ms": tot_copy,
            "dit_ms": tot_dit, "nfe": tot_nfe, "dec_ms": tot_dec, "n_chunks": tot_chunks,
            "wall_ms": wall_ms, "rtf": (wall_ms / 1000.0) / max(audio_sec, 1e-6),
        }


    def close(self):
        self.w.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-embed", required=True, help="Path to speaker embedding (.speaker.safetensors, .pt, or .npz)")
    ap.add_argument("--qairt-dir", default=None, help="Path to QAIRT 2.53.0.261127 directory (or set QAIRT_DIR)")
    ap.add_argument("--text", required=True)
    ap.add_argument("--caption", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--cfg-mode", choices=["independent", "alternating"], default="alternating")
    ap.add_argument("--schedule", choices=["linear", "sway"], default="sway")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--s-spk", type=int, default=None, choices=[16, 192])
    ap.add_argument("--no-split", action="store_true")
    args = ap.parse_args()

    if args.qairt_dir:
        QAIRT = args.qairt_dir
    s_spk = args.s_spk if args.s_spk is not None else (192 if args.ref_embed.endswith(".npz") else 16)
    eng = IrodoriNPUV4(s_spk=s_spk)
    eng.load_speaker_embed(args.ref_embed)
    fn = eng.synthesize if args.no_split else eng.synthesize_long
    res = fn(args.text, caption=args.caption, seed=args.seed, num_steps=args.steps, cfg_mode=args.cfg_mode, t_schedule=args.schedule)
    save_wav_48k(args.out, res["wav"])
    print("Saved", args.out, "audio=%.2fs bkt=%d DiT=%.1fms(%dNFE) DEC=%.1fms(%dch) WALL=%.1fms RTF=%.3f" % (res["audio_sec"], res["bucket"], res["dit_ms"], res["nfe"], res["dec_ms"], res["n_chunks"], res["wall_ms"], res["rtf"]))
    eng.close()
