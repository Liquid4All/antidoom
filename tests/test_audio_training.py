"""Audio FTPO training off the GPU: the frozen encoder makes no collective call, and a merged snapshot leaves the
adapter as it was."""

import json
import time
import types
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from torch import nn

from antidoom.audio_ftpo_train import save_merged
from antidoom.audio_protocol import use_independent_audio_lengths, weights_sha256

RANKS = 8


def _encoder():
    conformer = pytest.importorskip("liquid_audio.model.conformer.encoder")
    torch.manual_seed(0)
    return conformer.ConformerEncoder(feat_in=16, n_layers=1, d_model=16, n_heads=2, subsampling_factor=8,
                                      subsampling_conv_channels=8, pos_emb_max_len=32, xscaling=False).eval()


@torch.no_grad()
def _encode(encoder, frames):
    torch.manual_seed(frames)
    return encoder(audio_signal=torch.randn(1, 16, frames), length=torch.tensor([frames]))[0]


def test_the_encoder_reduces_across_ranks_unless_told_not_to():
    encoder = _encoder()
    with patch.object(dist, "is_initialized", return_value=True), patch.object(dist, "all_reduce") as reduce:
        _encode(encoder, 80)
        assert reduce.called
        reduce.reset_mock()
        use_independent_audio_lengths(types.SimpleNamespace(conformer=encoder))
        _encode(encoder, 80)
        assert not reduce.called
    with pytest.raises(ValueError):
        use_independent_audio_lengths(types.SimpleNamespace(conformer=nn.Linear(1, 1)))


def _rank(rank, folder):
    torch.set_num_threads(1)
    encoder = _encoder()
    # What one process alone computes, before a group exists.
    lengths = [80 + 40 * ((rank + i) % 5) for i in range(rank % 3 + 1)]
    alone = [_encode(encoder, n) for n in lengths]
    encoder = _encoder()
    use_independent_audio_lengths(types.SimpleNamespace(conformer=encoder))
    dist.init_process_group("gloo", init_method=f"file://{folder}/init", rank=rank, world_size=RANKS)
    done = []
    # Two updates; ranks skip examples and the last batch is uneven, so each prefills a different number of times.
    for update in range(2):
        prefills = lengths if update == 0 else lengths[: rank % 2]
        same = all(torch.equal(_encode(encoder, n), a) for n, a in zip(prefills, alone, strict=False))
        gradient = torch.tensor(float(len(prefills)))
        dist.all_reduce(gradient)
        done.append([same, gradient.item()])
    dist.destroy_process_group()
    (folder / f"{rank}.json").write_text(json.dumps(done))


def test_eight_ranks_with_uneven_prefills_finish_with_the_same_embeddings(tmp_path):
    pytest.importorskip("liquid_audio.model.conformer.encoder")
    ranks = mp.spawn(_rank, args=(tmp_path,), nprocs=RANKS, join=False)
    deadline = time.monotonic() + 240
    # `join` raises when a rank fails; ranks waiting on each other run into the deadline.
    while not ranks.join(timeout=5):
        if time.monotonic() > deadline:
            for p in ranks.processes:
                p.kill()
            pytest.fail("the ranks wait on each other")
    expected = [sum(r % 3 + 1 for r in range(RANKS)), sum(r % 2 for r in range(RANKS))]
    for rank in range(RANKS):
        assert json.loads((tmp_path / f"{rank}.json").read_text()) == [[True, total] for total in expected]


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8, bias=False)
        self.norm = nn.LayerNorm(8)

    def forward(self, x):
        return self.norm(self.q_proj(x))


class Audio(nn.Module):
    """A backbone beside audio weights stored under two names."""

    def __init__(self):
        super().__init__()
        self.lfm = Backbone()
        self.head = nn.Linear(8, 4, bias=False)
        self.tied = nn.Linear(8, 4, bias=False)
        self.tied.weight = self.head.weight


def test_a_snapshot_is_whole_bf16_and_leaves_the_adapter_live(tmp_path):
    torch.manual_seed(0)
    model = Audio().to(torch.bfloat16).requires_grad_(False)
    source = tmp_path / "base"
    source.mkdir()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    save_file(before, source / "model.safetensors")
    (source / "config.json").write_text("{}")
    model.lfm = get_peft_model(model.lfm, LoraConfig(r=2, target_modules=["q_proj"]))
    lora = [p for p in model.parameters() if p.requires_grad]
    assert {p.dtype for p in lora} == {torch.float32}
    with torch.no_grad():
        for p in lora:
            p.normal_()
    live = {k: v.clone() for k, v in model.state_dict().items()}

    save_merged(model, source, tmp_path / "steps" / "step_1")
    save_merged(model, source, tmp_path / "merged")
    first, last = (load_file(tmp_path / d / "model.safetensors") for d in ("steps/step_1", "merged"))
    assert first.keys() == before.keys() and {t.dtype for t in first.values()} == {torch.bfloat16}
    assert all(torch.equal(first[k], last[k]) for k in first)
    assert [k for k in before if not torch.equal(before[k], first[k])] == ["lfm.q_proj.weight"]
    delta = model.lfm.base_model.model.q_proj.get_delta_weight("default").float()
    assert torch.equal(first["lfm.q_proj.weight"], (before["lfm.q_proj.weight"].float() + delta).to(torch.bfloat16))
    assert all(torch.equal(v, live[k]) for k, v in model.state_dict().items())
    assert (tmp_path / "merged/config.json").exists()
    assert not list(tmp_path.rglob("*.tmp"))
    assert weights_sha256(source) != weights_sha256(tmp_path / "merged")


def test_a_failed_export_leaves_no_checkpoint(tmp_path):
    model, source = Audio(), tmp_path / "base"
    source.mkdir()
    with patch("antidoom.audio_ftpo_train.save_file", side_effect=OSError("disk full")), pytest.raises(OSError):
        save_merged(model, source, tmp_path / "step_1")
    assert not (tmp_path / "step_1").exists()
