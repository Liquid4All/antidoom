"""Write per-turn user WAVs for each sound condition and a replay manifest.

    augment.py TTS_OUT_DIR TEXT.jsonl GTM_USER_AUDIO.py OUT_DIR [COND,COND,... [K]]

With K, each conversation gets K of the listed conditions (seeded per conversation) instead of all;
with K and "rest", it gets the listed conditions those K left out.

clean  : TTS output as is
aug    : GTM USER augmentation (audio-etl gtm_user_audio.process_proactive_user_audio) at strength 1.0,
         the upper edge of what an augmented training set would contain
hard   : Gaussian noise at 5 dB SNR, 0.8x speed, -12 dB, 1.0 s lead / 2.5 s tail silence
reverb : synthetic room impulse response, RT60 0.6-1.0 s, fully wet
babble : 4 other bench speakers mixed underneath at 5 dB SNR
slow   : 0.7x speed only
phone  : 300-3400 Hz band, 8 kHz round trip, hard clipping at 30% of peak
far    : reverb + -18 dB + Gaussian noise at 15 dB SNR
"""

import hashlib
import importlib.util
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import signal

tts_dir, text_path, gtm_path, out_dir = map(Path, sys.argv[1:5])
ALL = ("clean", "aug", "hard", "reverb", "babble", "slow", "phone", "far")
conds = sys.argv[5].split(",") if len(sys.argv) > 5 else list(ALL)
spec = importlib.util.spec_from_file_location("gtm", gtm_path)
gtm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gtm)

SEED, SOURCE = 20261213, "dc3-antidoom-synthetic-v1"


def rng_for(key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f"{SEED}/{key}".encode()).digest()[:8], "little"))


def stretch(x, sr, rate):
    from audiomentations import TimeStretch

    return TimeStretch(min_rate=rate, max_rate=rate, leave_length_unchanged=False, p=1.0)(x.astype(np.float32), sr)


def noise(x, sr, rng, snr_db):
    return x + rng.normal(0, gtm._active_rms(x, sr) / 10 ** (snr_db / 20), x.shape).astype(np.float32)


def rir(sr, rng):
    rt60 = rng.uniform(0.6, 1.0)
    t = np.arange(int(rt60 * sr)) / sr
    h = rng.normal(0, 1, t.shape) * np.exp(-6.9 * t / rt60)
    h[0] = 1.0
    return (h / np.sqrt(np.sum(h**2))).astype(np.float32)


def reverb(x, sr, rng):
    y = signal.fftconvolve(x, rir(sr, rng))[: len(x) + sr // 2]
    return y * (gtm._active_rms(x, sr) / max(gtm._active_rms(y, sr), 1e-8))


def finish(x, sr):
    peak = float(np.max(np.abs(x)))
    if peak > gtm.PEAK_LIMIT:
        x = x * (gtm.PEAK_LIMIT / peak)
    return gtm._encode_wav(x.astype(np.float32), sr)


def transform(cond, wav, key, babble_pool):
    x, sr = gtm._decode_wav(wav)
    x = x.astype(np.float32)
    rng = rng_for(f"{cond}/{key}")
    if cond == "hard":
        x = noise(stretch(x, sr, 0.8), sr, rng, 5) * 10 ** (-12 / 20)
        x = np.pad(x, (int(1.0 * sr), int(2.5 * sr)))
    elif cond == "reverb":
        x = reverb(x, sr, rng)
    elif cond == "babble":
        mix = np.zeros_like(x)
        for i in rng.choice(len(babble_pool), 4, replace=False):
            b, bsr = gtm._decode_wav(babble_pool[i])
            b = np.resize(signal.resample_poly(b, sr, bsr) if bsr != sr else b, len(x))
            mix += b / max(gtm._active_rms(b, sr), 1e-8)
        x = x + mix / max(gtm._active_rms(mix, sr), 1e-8) * gtm._active_rms(x, sr) / 10 ** (5 / 20)
    elif cond == "slow":
        x = stretch(x, sr, 0.7)
    elif cond == "phone":
        x = signal.sosfilt(signal.butter(6, [300, 3400], "bandpass", fs=sr, output="sos"), x)
        x = signal.resample_poly(signal.resample_poly(x, 8000, sr), sr, 8000)
        c = 0.3 * float(np.max(np.abs(x)))
        x = np.clip(x, -c, c)
    elif cond == "far":
        x = noise(reverb(x, sr, rng) * 10 ** (-18 / 20), sr, rng, 15)
    return finish(x, sr)


def user_wavs(row):
    out = []
    for t in row["audio_chat"] or []:
        if t and t.get("role") == "user":
            out.append(
                next((c["audio"] for c in t["content"] if c.get("modality") == "audio" and c.get("audio")), None)
            )
    return out


texts = {json.loads(line)["conv_id"]: json.loads(line) for line in open(text_path)}


def iter_voiced():
    for path in sorted(tts_dir.glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            yield from batch.to_pylist()


babble_pool = []
if "babble" in conds:
    for row in iter_voiced():
        wavs = user_wavs(row)
        if wavs and wavs[0]:
            babble_pool.append((row["conversation_id"], wavs[0]))
        if len(babble_pool) == 64:
            break
    if len(babble_pool) < 5:
        raise ValueError("babble condition requires at least five conversations")

pick = int(sys.argv[6]) if len(sys.argv) > 6 else 0
rest = len(sys.argv) > 7 and sys.argv[7] == "rest"
out_dir.mkdir(parents=True, exist_ok=True)
count = manifest_rows = 0


def process_row(row):
    items, trace_rows = [], []
    cid = row["conversation_id"]
    wavs = user_wavs(row)
    if len(wavs) != len(texts[cid]["user_turns"]) or any(w is None for w in wavs):
        raise ValueError(f"incomplete USER audio: {cid}")
    use = conds
    if pick:
        picked = sorted(rng_for(f"pick/{cid}").choice(conds, pick, replace=False))
        use = [c for c in conds if c not in picked] if rest else picked
    for cond in use:
        paths = []
        for i, raw_wav in enumerate(wavs):
            w = raw_wav
            if cond == "aug":
                w, _, trace = gtm.process_proactive_user_audio(
                    w,
                    conversation_id=cid,
                    turn_index=i,
                    seed=SEED,
                    source_dataset_id=SOURCE,
                    music_selected=False,
                    music_manifest=None,
                    augmentation_strength=1.0,
                )
                trace_rows.append(
                    json.dumps(
                        {
                            "conv_id": cid,
                            "turn": i,
                            **{
                                k: trace[k]
                                for k in (
                                    "applied_family",
                                    "speed_factor",
                                    "attenuation_db",
                                    "leading_silence_s",
                                    "trailing_silence_s",
                                )
                            },
                        }
                    )
                    + "\n"
                )
            elif cond != "clean":
                w = transform(cond, w, f"{cid}/{i}", [b for other, b in babble_pool if other != cid])
            path = out_dir / cond / f"{cid}__t{i}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(w)
            paths.append(str(path))
        t = texts[cid]
        item = {
            "conv_id": cid,
            "group": t.get("group", t.get("family")),
            "source": t.get("source"),
            "condition": cond,
            "system": t["system"],
            "callee": t.get("callee", []),
            "wavs": paths,
            "split": t["split"],
        }
        items.append(json.dumps(item, ensure_ascii=False) + "\n")
    return items, trace_rows


workers = int(os.environ.get("AUG_WORKERS", "8"))
if workers < 1:
    raise ValueError("AUG_WORKERS must be positive")
with (
    ThreadPoolExecutor(max_workers=workers) as pool,
    (out_dir / "manifest.jsonl.tmp").open("w") as manifest,
    (out_dir / "aug_traces.jsonl").open("w") as traces,
):
    iterator = iter(iter_voiced())
    while batch := list(islice(iterator, 32)):
        for items, trace_rows in pool.map(process_row, batch):
            manifest.writelines(items)
            traces.writelines(trace_rows)
            manifest_rows += len(items)
            count += 1
            if count % 100 == 0:
                print("augmented conversations", count, "manifest rows", manifest_rows, flush=True)
if count != len(texts):
    raise ValueError(f"voiced pool coverage {count}/{len(texts)}")
(out_dir / "manifest.jsonl.tmp").replace(out_dir / "manifest.jsonl")
print("conversations", count, "manifest rows", manifest_rows, flush=True)
