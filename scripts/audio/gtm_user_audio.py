"""Bounded, reproducible USER audio processing for the English GTM car demo."""

from __future__ import annotations

import hashlib
import io
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np

POLICY_VERSION = "gtm-moderate-v2"
# Keep identity-based choices stable when comparing augmentation strengths.
SAMPLING_VERSION = "gtm-mild-v1"
TARGET_LUFS = -19.0
MAX_NORMALIZATION_GAIN_DB = 12.0
PEAK_LIMIT_DBFS = -1.0
PEAK_LIMIT = 10 ** (PEAK_LIMIT_DBFS / 20)
SPEECH_POLICY_VERSION = "nora-user-speech-v3"
SPEECH_MUSIC_FRACTION = 0.20


def validate_augmentation_strength(value: float | str) -> float:
    strength = float(value)
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("USER augmentation strength must be finite and between 0 and 1")
    return strength


def speech_music_plan(turns: list[tuple[str, int]], *, seed: int, source_dataset_id: str) -> dict[str, Any]:
    """Select the nearest possible 20% of a complete input, before canary limits.

    Ranking by source-bound hashes makes scheduling, row order and resume irrelevant.
    This is fixed-count sampling without replacement, not a conversation-level draw.
    """
    if not source_dataset_id or len(turns) != len(set(turns)):
        raise ValueError("Speech music selection needs a source dataset and distinct USER turns")
    count = math.floor(len(turns) * SPEECH_MUSIC_FRACTION + 0.5)
    ranked = sorted(
        turns,
        key=lambda turn: hashlib.sha256(
            repr((SPEECH_POLICY_VERSION, seed, source_dataset_id, *turn, "music")).encode()
        ).hexdigest(),
    )
    selected = set(ranked[:count])
    return {
        "policy": SPEECH_POLICY_VERSION,
        "source_dataset_id": source_dataset_id,
        "seed": seed,
        "selection": "fixed nearest 20% of complete input speech USER turns; before limit",
        "speech_user_turns": len(turns),
        "music_user_turns": count,
        "music_fraction": count / len(turns) if turns else 0,
        "turns": [
            {"conversation_id": identity, "turn_index": index, "music_selected": (identity, index) in selected}
            for identity, index in sorted(turns)
        ],
    }


def _rng(seed: int, *identity: object) -> np.random.Generator:
    key = repr((SAMPLING_VERSION, seed, *identity)).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "big"))


def _decode_wav(audio: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(audio), "rb") as reader:
        if reader.getnchannels() != 1 or reader.getsampwidth() != 2 or reader.getcomptype() != "NONE":
            raise ValueError("GTM USER audio must be uncompressed mono PCM16 WAV")
        sample_rate = reader.getframerate()
        samples = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if sample_rate < 16000 or not samples.size:
        raise ValueError("GTM USER audio must contain samples at a rate of at least 16 kHz")
    return samples, sample_rate


def _encode_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    if not np.isfinite(samples).all():
        raise ValueError("Cannot export non-finite USER audio")
    # Saturate before integer conversion: casting an out-of-range float wraps PCM.
    pcm = np.rint(np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _metrics(samples: np.ndarray, sample_rate: int) -> dict[str, Any]:
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite samples in USER processing")
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    loudness = None
    if samples.size >= math.ceil(0.4 * sample_rate) and peak > 0:
        import pyloudnorm

        measured = float(pyloudnorm.Meter(sample_rate).integrated_loudness(samples))
        if math.isfinite(measured):
            loudness = measured
    return {
        "duration_s": samples.size / sample_rate,
        "peak": peak,
        "peak_dbfs": 20 * math.log10(peak) if peak else None,
        "rms_dbfs": 20 * math.log10(rms) if rms else None,
        "lufs": loudness,
        "float_out_of_range_samples": int(np.count_nonzero(np.abs(samples) > 1.0)),
    }


def _normalize(samples: np.ndarray, before: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    if before["peak"] < 0.0001:
        return samples.copy(), {
            "method": "near_silence_unchanged",
            "requested_gain_db": 0.0,
            "gain_db": 0.0,
            "loudness_gain_db": 0.0,
            "headroom_gain_db": 0.0,
            "target_lufs": TARGET_LUFS,
            "max_boost_db": MAX_NORMALIZATION_GAIN_DB,
            "limited_by_headroom": False,
        }
    if before["lufs"] is not None:
        requested_db = TARGET_LUFS - before["lufs"]
        method = "integrated_lufs"
    else:
        requested_db = -22.0 - before["rms_dbfs"]
        method = "short_clip_rms_fallback"
    headroom_db = 20 * math.log10(PEAK_LIMIT / before["peak"])
    loudness_gain_db = min(requested_db, MAX_NORMALIZATION_GAIN_DB)
    gain_db = min(loudness_gain_db, headroom_db)
    normalized = (samples * 10 ** (gain_db / 20)).astype(np.float32)
    normalized = np.clip(normalized, -PEAK_LIMIT, PEAK_LIMIT)
    return normalized, {
        "method": method,
        "target_lufs": TARGET_LUFS,
        "requested_gain_db": requested_db,
        "gain_db": gain_db,
        "loudness_gain_db": loudness_gain_db,
        "headroom_gain_db": gain_db - loudness_gain_db,
        "max_boost_db": MAX_NORMALIZATION_GAIN_DB,
        "limited_by_headroom": headroom_db < min(requested_db, MAX_NORMALIZATION_GAIN_DB),
    }


def _microphone(
    samples: np.ndarray, sample_rate: int, rng: np.random.Generator, *, expanded: bool = False
) -> tuple[np.ndarray, dict[str, Any]]:
    from audiomentations import HighPassFilter, LowPassFilter, PeakingFilter

    choice = int(rng.integers(3))
    high = (80, 320) if expanded else (100, 240)
    low = (2400, 6500) if expanded else (2800, 5500)
    center = (300, 4000) if expanded else (400, 3500)
    gain = 6 if expanded else 5
    if choice == 0:
        transform = HighPassFilter(min_cutoff_freq=high[0], max_cutoff_freq=high[1], min_rolloff=18, max_rolloff=18, p=1.0)
        parameters = {"cutoff_freq": float(rng.uniform(*high)), "rolloff": 18}
    elif choice == 1:
        transform = LowPassFilter(min_cutoff_freq=low[0], max_cutoff_freq=low[1], min_rolloff=18, max_rolloff=18, p=1.0)
        parameters = {"cutoff_freq": float(rng.uniform(*low)), "rolloff": 18}
    else:
        transform = PeakingFilter(
            min_center_freq=center[0],
            max_center_freq=center[1],
            min_gain_db=-gain,
            max_gain_db=gain,
            min_q=0.7,
            max_q=1.2,
            p=1.0,
        )
        parameters = {
            "center_freq": float(rng.uniform(*center)),
            "gain_db": float(rng.uniform(-gain, gain)),
            "q_factor": float(rng.uniform(0.7, 1.2)),
        }
    transform.parameters = {"should_apply": True, **parameters}
    transform.freeze_parameters()
    return transform(samples, sample_rate), {"class": type(transform).__name__, "parameters": transform.parameters.copy()}


def _coloration(
    samples: np.ndarray, sample_rate: int, family: str, rng: np.random.Generator
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if family == "microphone":
        colored, effect = _microphone(samples, sample_rate, rng)
        return colored, [effect]
    if family == "environment":
        snr_db = float(rng.uniform(18, 28))
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        noise_std = rms / 10 ** (snr_db / 20)
        colored = samples + rng.normal(0, noise_std, samples.shape).astype(np.float32)
        return colored, [{"class": "AddGaussianSNR", "parameters": {"snr_db": snr_db, "noise_std": noise_std}}]
    if family == "corruption":
        bits = int(rng.integers(10, 15))
        steps = 2 ** (bits - 1)
        return np.round(samples * steps) / steps, [{"class": "BitCrush", "parameters": {"bit_depth": bits}}]
    return samples.copy(), []


def _speed(samples: np.ndarray, sample_rate: int, speed_factor: float) -> np.ndarray:
    if speed_factor == 1.0:
        return samples
    from audiomentations import TimeStretch

    transform = TimeStretch(min_rate=speed_factor, max_rate=speed_factor, leave_length_unchanged=False, p=1.0)
    transform.parameters = {"should_apply": True, "rate": speed_factor}
    transform.freeze_parameters()
    return transform(samples, sample_rate)


def process_user_audio(
    wav: bytes,
    *,
    conversation_id: str,
    turn_index: int,
    seed: int,
    speed_factor: float = 1.0,
) -> tuple[bytes, bytes, dict[str, Any]]:
    """Return final audio, normalized pre-volume audio and a processing trace.

    Reference selection and TTS remain the caller's responsibility. Each turn gets
    one moderate coloration at most, followed by speed, normalization and then volume.
    Attenuation is fixed across its conversation and is never normalized away.
    """
    if not math.isfinite(speed_factor) or not 1.0 <= speed_factor <= 1.5:
        raise ValueError("GTM speed factor must be between 1.0 and 1.5")
    samples, sample_rate = _decode_wav(wav)
    before = _metrics(samples, sample_rate)
    rng = _rng(seed, conversation_id, turn_index, "coloration")
    family = str(rng.choice(["none", "microphone", "environment", "corruption"], p=[0.35, 0.3, 0.2, 0.15]))
    near_silence = before["peak"] < 0.0001
    applied_family = "none" if near_silence else family
    colored, effects = _coloration(samples, sample_rate, applied_family, rng)
    sped = _speed(colored, sample_rate, speed_factor)
    after_effects = _metrics(sped, sample_rate)
    normalized, normalization = _normalize(sped, after_effects)
    normalized_wav = _encode_wav(normalized, sample_rate)
    normalized_metrics = _metrics(normalized, sample_rate)
    normalization["achieved_lufs"] = normalized_metrics["lufs"]
    attenuation_db = float(_rng(seed, conversation_id, "attenuation").choice([0.0, 0.0, 1.5, 3.0, 4.5, 6.0]))
    final = (normalized * 10 ** (-attenuation_db / 20)).astype(np.float32)
    # Roundoff guard only: normalization applies uniform gain with peak headroom.
    final = np.clip(final, -PEAK_LIMIT, PEAK_LIMIT)
    final_wav = _encode_wav(final, sample_rate)
    exported, _ = _decode_wav(final_wav)
    return (
        final_wav,
        normalized_wav,
        {
            "policy": POLICY_VERSION,
            "sampling_version": SAMPLING_VERSION,
            "stage_order": ["coloration", "speed", "normalization_with_peak_headroom", "volume_attenuation"],
            "raw_sha256": hashlib.sha256(wav).hexdigest(),
            "normalized_sha256": hashlib.sha256(normalized_wav).hexdigest(),
            "augmented_sha256": hashlib.sha256(final_wav).hexdigest(),
            "seed": seed,
            "rng_scope": "sha256(sampling_version, seed, conversation, turn); conversation-only attenuation",
            "selected_family": family,
            "applied_family": applied_family,
            "families": [applied_family] if applied_family != "none" else [],
            "effects": effects,
            "near_silence_skipped_coloration": near_silence,
            "normalization": normalization,
            "speed_factor": speed_factor,
            "speed_leave_length_unchanged": False,
            "attenuation_db": attenuation_db,
            "peak_limit_dbfs": PEAK_LIMIT_DBFS,
            "peak_protection_gain_db": normalization["headroom_gain_db"],
            "before": before,
            "after_effects": after_effects,
            "normalized": normalized_metrics,
            "after": _metrics(exported, sample_rate),
        },
    )


def _active_rms(samples: np.ndarray, sample_rate: int) -> float:
    """Estimate speech level on energetic 20 ms frames, excluding endpoint padding."""
    frame = max(1, sample_rate // 50)
    energies = np.array(
        [np.mean(samples[offset : offset + frame].astype(np.float64) ** 2) for offset in range(0, samples.size, frame)]
    )
    selected = energies >= max(float(energies.max()) * 0.01, 1e-12)
    return float(np.sqrt(energies[selected].mean())) if selected.any() else 0.0


def process_proactive_user_audio(
    wav: bytes,
    *,
    conversation_id: str,
    turn_index: int,
    seed: int,
    source_dataset_id: str,
    music_selected: bool,
    music_manifest: Path | None,
    augmentation_strength: float = 1.0,
) -> tuple[bytes, bytes, dict[str, Any]]:
    """Apply per-utterance speech augmentation; return final, clean and provenance.

    Music selection is supplied by the complete-input fixed-count plan. It is
    independent of the existing 20% Gaussian-noise family, permitting both together.
    Stretching retains the complete waveform; endpoint padding is added afterwards.
    No recognition, ASR, word-level QA or label changes occur here.

    Strength scales degradation toward clean speech, preserving event sampling.
    Noise/music amplitudes and microphone/quantization wet mixes scale linearly;
    speed deviation, attenuation dB and added silence durations do likewise.
    Normalization and protective peak headroom remain fixed.
    """
    strength = validate_augmentation_strength(augmentation_strength)
    if not source_dataset_id or (music_selected and music_manifest is None):
        raise ValueError("Proactive USER processing requires source identity and selected music assets")
    samples, sample_rate = _decode_wav(wav)
    before = _metrics(samples, sample_rate)
    context = (SPEECH_POLICY_VERSION, source_dataset_id, conversation_id, turn_index)
    rng = _rng(seed, *context, "coloration")
    family = str(rng.choice(["none", "microphone", "environment", "corruption"], p=[0.35, 0.3, 0.2, 0.15]))
    # Keep the 20% Gaussian family independent of music. About 15% overall are
    # additionally clean of speed, volume and endpoint changes.
    clean_variant = not music_selected and family == "none" and _rng(seed, *context, "clean").random() < 0.15 / (0.8 * 0.35)
    near_silence = before["peak"] < 0.0001
    applied_family = "none" if near_silence or strength == 0 else family
    effects: list[dict[str, Any]]
    if applied_family == "environment":
        snr_db = float(rng.uniform(12, 28)) - 20 * math.log10(strength)
        noise_std = _active_rms(samples, sample_rate) / 10 ** (snr_db / 20)
        colored = samples + rng.normal(0, noise_std, samples.shape).astype(np.float32)
        effects = [{"class": "AddGaussianSNR", "parameters": {"snr_db": snr_db, "noise_std": noise_std}}]
    elif applied_family == "microphone":
        colored, effect = _microphone(samples, sample_rate, rng, expanded=True)
        if strength != 1:
            colored = samples + strength * (colored - samples)
        effect["wet_mix"] = strength
        effects = [effect]
    else:
        colored, effects = _coloration(samples, sample_rate, applied_family, rng)
        if applied_family == "corruption":
            if strength != 1:
                colored = samples + strength * (colored - samples)
            effects[0]["wet_mix"] = strength
    sampled_speed = float(_rng(seed, *context, "speed").choice([1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]))
    speed = 1.0 if clean_variant else 1.0 + strength * (sampled_speed - 1.0)
    sped = _speed(colored, sample_rate, speed)
    normalized, normalization = _normalize(sped, _metrics(sped, sample_rate))
    attenuation = 0.0 if clean_variant else strength * float(_rng(seed, *context, "volume").uniform(0, 9))
    foreground = (normalized * 10 ** (-attenuation / 20)).astype(np.float32)
    active_rms = _active_rms(foreground, sample_rate)
    endpoint_rng = _rng(seed, *context, "endpoints")
    leading_s = 0.0 if clean_variant else strength * float(endpoint_rng.choice([0, 0.15, 0.4], p=[0.6, 0.25, 0.15]))
    trailing_s = 0.0 if clean_variant else strength * float(endpoint_rng.choice([0, 0.4, 1.6, 1.8], p=[0.45, 0.2, 0.25, 0.1]))
    leading, trailing = round(leading_s * sample_rate), round(trailing_s * sample_rate)
    final: np.ndarray = np.pad(foreground, (leading, trailing))
    music: dict[str, Any] = {"selected": music_selected, "applied": False}
    if music_selected and strength > 0:
        from audio_etl.toolbox import gtm_non_speech_audio

        if music_manifest is None:
            raise ValueError("Selected USER speech music has no asset manifest")
        music_rng = _rng(seed, *context, "music_crop_and_level")
        background, asset = gtm_non_speech_audio._music_crop(music_manifest, final.size, music_rng, sample_rate=sample_rate)
        snr_db = float(music_rng.uniform(8, 24)) - 20 * math.log10(strength)
        background_rms = float(np.sqrt(np.mean(background.astype(np.float64) ** 2)))
        gain = active_rms / (10 ** (snr_db / 20) * background_rms)
        final = final + background * gain
        music.update(
            applied=True,
            asset=asset,
            active_foreground_rms=active_rms,
            speech_to_music_snr_db=snr_db,
            music_gain_db=20 * math.log10(gain) if gain > 0 else None,
            music_rms_before_gain=background_rms,
            background_covers_endpoint_padding=True,
        )
    peak = float(np.max(np.abs(final)))
    shared_gain = min(1.0, PEAK_LIMIT / peak) if peak > 0 else 1.0
    final = (final * shared_gain).astype(np.float32)
    final_wav = _encode_wav(final, sample_rate)
    exported, _ = _decode_wav(final_wav)
    return (
        final_wav,
        wav,
        {
            "policy": SPEECH_POLICY_VERSION,
            "augmentation_strength": strength,
            "source_dataset_id": source_dataset_id,
            "seed": seed,
            "conversation_id": conversation_id,
            "turn_index": turn_index,
            "rng_scope": "source dataset, seed, conversation, USER turn, independent stage",
            "stage_order": [
                "coloration",
                "complete_waveform_speed",
                "foreground_normalization",
                "per_turn_volume",
                "endpoint_padding",
                "music",
                "shared_peak_gain",
            ],
            "clean_variant": clean_variant,
            "selected_family": family,
            "applied_family": applied_family,
            "families": [applied_family] if applied_family != "none" else [],
            "effects": effects,
            "normalization": normalization,
            "speed_factor": speed,
            "speed_leave_length_unchanged": False,
            "attenuation_db": attenuation,
            "leading_silence_s": leading_s,
            "trailing_silence_s": trailing_s,
            "foreground_samples": int(foreground.size),
            "music": music,
            "shared_peak_gain_db": 20 * math.log10(shared_gain),
            "peak_limit_dbfs": PEAK_LIMIT_DBFS,
            "raw_sha256": hashlib.sha256(wav).hexdigest(),
            "padded_sha256": hashlib.sha256(wav).hexdigest(),
            "augmented_sha256": hashlib.sha256(final_wav).hexdigest(),
            "before": before,
            "after": _metrics(exported, sample_rate),
        },
    )
