"""The native LFM2A frontend minimum: resample first, then right-pad to two mel hops."""


def add_user_audio(chat, wave, sample_rate):
    import torch
    import torchaudio

    if wave.ndim != 2 or wave.shape[0] != 1 or wave.shape[1] == 0:
        raise ValueError("expected nonempty mono USER audio")
    original = int(wave.shape[1])
    device = next(chat.proc.audio.buffers()).device
    wave = torchaudio.functional.resample(wave.to(device=device), sample_rate, 16_000)
    resampled = int(wave.shape[1])
    minimum = 2 * int(chat.proc.audio.hop_length)
    padding = max(0, minimum - resampled)
    if padding:
        wave = torch.nn.functional.pad(wave, (0, padding))
    chat.add_audio(wave, 16_000)
    return {
        "original_samples": original,
        "source_rate": sample_rate,
        "resampled_samples": resampled,
        "prepared_samples": int(wave.shape[1]),
        "zero_padding_samples": padding,
        "prepared_rate": 16_000,
        "minimum_mel_frames": 2,
    }
