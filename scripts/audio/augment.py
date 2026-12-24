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
import sys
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

SEED, SOURCE = 20261117, "doomloop-audio-bench-ja"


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
            out.append(next((c["audio"] for c in t["content"] if c.get("modality") == "audio" and c.get("audio")), None))
    return out


texts = {json.loads(line)["conv_id"]: json.loads(line) for line in open(text_path)}
rows = [r for p in sorted(tts_dir.rglob("*.parquet")) for r in pq.read_table(p).to_pylist()]
convs, missing = {}, []
for r in rows:
    cid = r["conversation_id"]
    wavs = user_wavs(r)
    if len(wavs) != len(texts[cid]["user_turns"]) or any(w is None for w in wavs):
        missing.append(cid)
    else:
        convs[cid] = wavs
if missing:
    raise SystemExit(f"{len(missing)} conversations lack audio for a user turn: {missing[:10]}")
babble_pool = [w for cid in sorted(convs) for w in convs[cid][:1]]

pick = int(sys.argv[6]) if len(sys.argv) > 6 else 0
rest = len(sys.argv) > 7 and sys.argv[7] == "rest"
manifest, traces = [], []
for cid in sorted(convs):
    use = conds
    if pick:
        picked = sorted(rng_for(f"pick/{cid}").choice(conds, pick, replace=False))
        use = [c for c in conds if c not in picked] if rest else picked
    for cond in use:
        paths = []
        for i, w in enumerate(convs[cid]):
            if cond == "aug":
                w, _, tr = gtm.process_proactive_user_audio(
                    w, conversation_id=cid, turn_index=i, seed=SEED, source_dataset_id=SOURCE,
                    music_selected=False, music_manifest=None, augmentation_strength=1.0)
                traces.append({"conv_id": cid, "turn": i, **{k: tr[k] for k in ("applied_family", "speed_factor", "attenuation_db", "leading_silence_s", "trailing_silence_s")}})
            elif cond != "clean":
                w = transform(cond, w, f"{cid}/{i}", [b for b in babble_pool if b is not convs[cid][0]])
            p = out_dir / cond / f"{cid}__t{i}.wav"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(w)
            paths.append(str(p))
        t = texts[cid]
        manifest.append({"conv_id": cid, "group": t.get("group", t.get("family")), "source": t.get("source"),
                         "condition": cond, "system": t["system"], "callee": t.get("callee", []), "wavs": paths})
with open(out_dir / "manifest.jsonl", "w") as f:
    f.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest)
with open(out_dir / "aug_traces.jsonl", "w") as f:
    for t in traces:
        f.write(json.dumps(t) + "\n")
print("conversations", len(convs), "manifest rows", len(manifest))
