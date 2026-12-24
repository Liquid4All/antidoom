"""Mine FTPO pairs from an LFM2.5-Audio model answering spoken user turns.

Each conversation is rolled out the way the deployed voice engine runs it (llama-liquid-audio-server
driven by denso-demo), under the config's rollout protocol (antidoom.audio_protocol): per user turn, a
text-only decision pass that opens with a tool call, <|mixed_start|> or <pass>; each tool call is
answered [{"status": "ok"}], and the conversation ends right after a turn's last allowed result; after
<|mixed_start|> a speech pass in a new assistant turn interleaves text tokens with audio frames, in the
checkpoint's own ratio. The model's own replies, audio included, stay in the context for later turns. A
row's callee events (system messages the platform sends unprompted) come after the system prompt, each
answered with the same passes before the first user turn.

The text stream of each speech pass is checked for inner repetition with the same detector and
rejected-token rule as the text pipeline. A loop yields one pair: the interleaved context up to the
loop-starting text token, that token as rejected, and alternatives from its top logprobs as chosen.
A conversation stops at its first loop.

    python -m antidoom.audio_mine -c CONFIG --model DIR --input-jsonl IN --output-dir OUT \
        [--split heldout] [--shard I --num-shards N]

identity-<shard>.json holds what the shard ran with (weights, config, protocol, input, shard); a re-run
with any other is refused, and antidoom.collect_audio_pairs checks every pair against it. The process
exits 1 when a conversation failed; run it again to retry those.

Input rows: {"conv_id", "system", "callee": [event text], "wavs": [path per user turn], ...metadata}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from torch import nn

from antidoom.audio_protocol import (
    TOOL_RESULT,
    AudioProtocol,
    add_user_audio,
    bind_run,
    file_sha256,
    weights_sha256,
)
from antidoom.config import GenerationConfig, load_config
from antidoom.generate import select_rejected_token_index_token_aware
from antidoom.repetition import find_inner_repetition
from antidoom.sampling import select_chosen_tokens
from antidoom.tokens import TokenState, decode_token

AUDIO_EOS = 2048
CHECK_EVERY = 32


@dataclass
class Segment:
    """Generated assistant content in model order: ("T", token_id) or ("A", [8 codes])."""

    items: list[tuple[str, Any]] = field(default_factory=list)

    def text_ids(self) -> list[int]:
        return [v for k, v in self.items if k == "T"]

    def to_json(self) -> list[Any]:
        return [v if k == "T" else {"a": v} for k, v in self.items]


class Rollout:
    def __init__(self, model, proc, gen: GenerationConfig, max_steps: int, protocol: AudioProtocol) -> None:
        from liquid_audio import ChatState, LFMModality

        self.model, self.proc, self.gen, self.max_steps = model, proc, gen, max_steps
        self.protocol = protocol
        self.ChatState, self.M = ChatState, LFMModality
        tok = proc.text
        self.tok = tok
        self.ids = {s: tok.convert_tokens_to_ids(s) for s in (
            "<|im_end|>", "<|mixed_start|>", "<|tool_call_start|>", "<|tool_call_end|>", "<|text_end|>")}
        self.pass_first = tok.encode("<pass>", add_special_tokens=False)[0]
        self.n_logprobs = gen.top_logprobs if gen.top_logprobs and gen.top_logprobs > 0 else 20

    def _load(self, path: str) -> tuple[torch.Tensor, int]:
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(wav.mean(1)).unsqueeze(0), sr

    def _append(self, chat, seg: Segment) -> None:
        if not seg.items:
            return
        text = [v for k, v in seg.items if k == "T"]
        audio = [v for k, v in seg.items if k == "A"]
        dev = chat.text.device
        audio_out = (torch.tensor(audio, dtype=chat.audio_out.dtype, device=dev).T if audio
                     else chat.audio_out.new_empty((self.model.codebooks, 0)))
        chat.append(
            text=torch.tensor([text], dtype=chat.text.dtype, device=dev).reshape(1, -1),
            audio_out=audio_out,
            modality_flag=torch.tensor(
                [self.M.TEXT if k == "T" else self.M.AUDIO_OUT for k, _ in seg.items], device=dev
            ),
        )

    def _prefill(self, chat):
        in_emb = self.model._prefill(
            text=chat.text, audio_in=chat.audio_in, audio_in_lens=chat.audio_in_lens,
            audio_out=chat.audio_out, modality_flag=chat.modality_flag,
        )
        out = self.model.lfm(inputs_embeds=in_emb, use_cache=True)
        return out.last_hidden_state[0, -1], out.past_key_values

    def _step(self, emb, cache):
        out = self.model.lfm(inputs_embeds=emb, past_key_values=cache, use_cache=True)
        return out.last_hidden_state[0, -1], out.past_key_values

    def _text_logits(self, hidden) -> torch.Tensor:
        return nn.functional.linear(hidden, self.model.lfm.embed_tokens.weight).float()

    def _sample_text(self, logits: torch.Tensor) -> int:
        # Same order as vLLM: temperature, top-k, top-p, min-p.
        t = self.gen.temperature
        if not t or t <= 0:
            return int(logits.argmax())
        logits = logits / t
        k = self.gen.top_k
        if k and 0 < k < logits.numel():
            floor = torch.topk(logits, k).values[-1]
            logits = logits.masked_fill(logits < floor, -float("inf"))
        probs = logits.softmax(-1)
        p = self.gen.top_p
        if p is not None and 0 < p < 1:
            sp, si = probs.sort(descending=True)
            drop = sp.cumsum(-1) - sp > p
            probs = probs.scatter(-1, si, sp.masked_fill(drop, 0))
        mp = self.gen.min_p
        if mp is not None and 0 < mp <= 1:
            probs = probs.masked_fill(probs < mp * probs.max(), 0)
        return int(torch.multinomial(probs / probs.sum(), 1))

    def _embed_text(self, tid: int):
        return self.model.lfm.embed_tokens(torch.tensor([[tid]], device=self.model.lfm.device))

    def _audio_frame(self, hidden) -> torch.Tensor:
        """One frame at the protocol's sampling. As in the native decoder, only codebook 0 can end the audio."""
        model = self.model
        depth = model.depth_linear(hidden).reshape(model.codebooks, model.depthformer_dim)
        token, cache, frame = torch.zeros_like(depth[0]), None, []
        for i in range(model.codebooks):
            out, cache = model.depthformer.forward_cached((depth[i] + token)[None, None, :], cache)
            logits = model.depth_embeddings[i].get_logits(out.squeeze()).float()
            if i:
                logits[AUDIO_EOS] = -float("inf")
            logits = logits / self.protocol.audio_temperature
            floor = torch.topk(logits, self.protocol.audio_top_k).values[-1]
            code = torch.multinomial(logits.masked_fill(logits < floor, -float("inf")).softmax(0), 1)
            frame.append(code)
            token = model.depth_embeddings[i](code).squeeze()
        return torch.cat(frame)

    def decision(self, chat) -> tuple[str, Segment]:
        """Text-only pass, mirroring runner.cpp's decision-turn rules.

        Returns (shape, segment): speech (bare <|mixed_start|>), tool, pass, end (EOG first), text
        (anything else the model kept writing after a sampled <|mixed_start|>), or budget.
        """
        hidden, cache = self._prefill(chat)
        seg = Segment()
        for i in range(self.max_steps):
            tid = self._sample_text(self._text_logits(hidden))
            if i == 0:
                if tid == self.pass_first:
                    seg.items = [("T", t) for t in self.tok.encode("<pass>", add_special_tokens=False)]
                    return "pass", seg
                if tid == self.ids["<|im_end|>"]:
                    return "end", seg
                if tid not in (self.ids["<|mixed_start|>"], self.ids["<|tool_call_start|>"]):
                    # The server swaps an unexpected opening for the hand-off and forces <|im_end|>.
                    seg.items = [("T", self.ids["<|mixed_start|>"])]
                    return "speech", seg
            if tid == self.ids["<|im_end|>"]:
                first = seg.items[0][1]
                if first == self.ids["<|tool_call_start|>"]:
                    return "tool", seg
                return ("speech" if len(seg.items) == 1 else "text"), seg
            seg.items.append(("T", tid))
            hidden, cache = self._step(self._embed_text(tid), cache)
        return "budget", seg

    def speech(self, chat) -> tuple[Segment, dict[int, list[tuple[str, float]]], dict[str, Any] | None]:
        """Interleaved text+audio pass. Stops early once the text stream loops."""
        hidden, cache = self._prefill(chat)
        seg = Segment()
        logprobs: dict[int, list[tuple[str, float]]] = {}
        text_mode, left, text_done = True, self.model.conf.interleaved_n_text, False
        audio_done = False
        n_text, hit = 0, None
        for _ in range(self.max_steps):
            left -= 1
            if text_mode:
                logits = self._text_logits(hidden)
                tid = self._sample_text(logits)
                if tid == self.ids["<|im_end|>"]:
                    break
                lp = logits.log_softmax(-1)
                top = torch.topk(lp, self.n_logprobs)
                logprobs[n_text] = list(zip(self.tok.convert_ids_to_tokens(top.indices.tolist()), top.values.tolist(), strict=True))
                seg.items.append(("T", tid))
                n_text += 1
                if n_text % CHECK_EVERY == 0:
                    hit = self._loop(seg)
                    if hit:
                        break
                if tid == self.ids["<|text_end|>"]:
                    text_done = True
                if not audio_done and (not left or text_done):
                    text_mode, left = False, self.model.conf.interleaved_n_audio
                emb = self._embed_text(tid)
            else:
                frame = self._audio_frame(hidden)
                if not left and not text_done:
                    text_mode, left = True, self.model.conf.interleaved_n_text
                if frame[0] == AUDIO_EOS:
                    frame[:] = AUDIO_EOS
                    # The audio is over: whatever the model still writes is text.
                    text_mode, audio_done = True, True
                seg.items.append(("A", frame.tolist()))
                emb = self.model.audio_embedding(frame + self.model.codebook_offsets).sum(0)[None, None, :]
            hidden, cache = self._step(emb, cache)
        else:
            return seg, logprobs, self._loop(seg) or {"cut": True}
        return seg, logprobs, hit or self._loop(seg)

    def _loop(self, seg: Segment) -> dict[str, Any] | None:
        ids = seg.text_ids()
        state = TokenState("")
        state.append(self.tok.convert_ids_to_tokens(ids), {})
        rep = {"min_repeats": 4, "max_period": 1024, "min_period": 1, "min_total_repeated": 60,
               "sample_len": 16, "sample_interval": 128, **self.gen.repetition}
        detected, h = find_inner_repetition(state.text, **rep)
        if not detected or h is None:
            return None
        return {"hit": h, "state": state, "ids": ids}

    def pair(self, seg: Segment, logprobs, found) -> dict[str, Any] | None:
        if "hit" not in found:
            return None
        h, state, ids = found["hit"], found["state"], found["ids"]
        idx = select_rejected_token_index_token_aware(state, h.start, h.repeat_start, h.end, ids)
        if idx is None or idx not in logprobs:
            return None
        rejected_raw = state.token_strings[idx]
        g = self.gen
        chosen_raw, chosen_dec = select_chosen_tokens(
            logprobs[idx], rejected_token=rejected_raw, temperature=g.temperature,
            min_p=g.chosen_min_p if g.chosen_min_p is not None else g.min_p,
            top_k=g.chosen_top_k, max_tokens=g.chosen_max_tokens,
            min_decoded_chars=(g.skip_decoded_shorter_than if g.skip_decoded_shorter_than is not None
                               else g.chosen_min_decoded_chars),
            require_alnum=g.chosen_require_alnum,
            skip_raw_token_substrings=self.gen.chosen_skip_raw_token_substrings,
        )
        if not chosen_raw:
            return None
        # Position of the rejected text token inside the interleaved segment.
        cut, seen = 0, -1
        for cut, (k, _) in enumerate(seg.items):
            seen += k == "T"
            if seen == idx:
                break
        return {
            "prefix": Segment(seg.items[:cut]).to_json(),
            "rejected_id": ids[idx],
            "rejected_decoded": decode_token(rejected_raw),
            "multi_chosen_decoded": chosen_dec,
            "multi_chosen_id": self.tok.convert_tokens_to_ids(chosen_raw),
            "generation_before": "".join(decode_token(t) for t in state.token_strings[:idx]),
            "repetition": {"period": h.period, "repeats": h.repeats, "snippet": h.snippet,
                           "rejected_token_index": idx},
        }

    @torch.no_grad()
    def run(self, row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        chat = self.ChatState(self.proc)
        if row["system"]:
            chat.new_turn("system")
            chat.add_text(row["system"])
            chat.end_turn()
        turns: list[dict[str, Any]] = []
        inputs = [("event", e) for e in row.get("callee") or []] + [("wav", p) for p in row["wavs"]]
        for ti, (kind, value) in enumerate(inputs):
            if kind == "event":
                chat.new_turn("system")
                chat.add_text(value)
            else:
                wav, sr = self._load(value)
                chat.new_turn("user")
                add_user_audio(chat, wav, sr)
            chat.end_turn()
            # passes replay the context in order: decision / tool / speech, each with its segment.
            passes: list[dict[str, Any]] = []
            turns.append({kind: value, "passes": passes})
            for _ in range(self.protocol.max_tool_rounds):
                chat.new_turn("assistant")
                kind, seg = self.decision(chat)
                self._append(chat, seg)
                chat.end_turn()
                passes.append({"kind": "decision", "shape": kind, "seg": seg.to_json(),
                               "text": self.tok.decode(seg.text_ids())})
                if kind == "budget":
                    return {"turns": _strip(turns), "loop": False, "stopped": "decision_budget"}, None
                if kind == "tool":
                    chat.new_turn("tool")
                    chat.add_text(self.protocol.tool_text(TOOL_RESULT))
                    chat.end_turn()
                    passes.append({"kind": "tool", "text": TOOL_RESULT})
                    continue
                if kind != "speech":
                    break
                chat.new_turn("assistant")
                seg, logprobs, found = self.speech(chat)
                summary = {"kind": "speech", "text": self.tok.decode(seg.text_ids()),
                           "audio_frames": sum(k == "A" for k, _ in seg.items),
                           "cut": bool(found and found.get("cut"))}
                if found and "cut" in found:
                    passes.append(summary)
                    return {"turns": _strip(turns), "loop": False, "stopped": "speech_budget"}, None
                if found:
                    pair = self.pair(seg, logprobs, found)
                    if pair:
                        pair.update({"turn_index": ti, "context_turns": json.loads(json.dumps(turns))})
                    passes.append(summary)
                    return {"turns": _strip(turns), "loop": True, "loop_turn": ti}, pair
                self._append(chat, seg)
                chat.end_turn()
                passes.append({**summary, "seg": seg.to_json()})
                break
            else:
                return {"turns": _strip(turns), "loop": False, "stopped": "tool_rounds"}, None
        return {"turns": _strip(turns), "loop": False}, None


def _strip(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"passes": [{k: v for k, v in p.items() if k != "seg"} for p in t["passes"]]} for t in turns]


def conversation_key(row: dict[str, Any], temperature: float) -> str:
    return f"{row['conv_id']}|{row.get('condition', '')}|t{temperature}"


def committed(gen_path: Path, pair_path: Path) -> set[str]:
    """The keys an earlier run of this shard finished, after dropping what it left unfinished: a line cut off by a
    crash, and the pairs of conversations with no finished generation, which run again and may give no pair."""
    generations = {r["key"]: r for r in _read_jsonl(gen_path)}
    done = {k: r for k, r in generations.items() if r.get("status") != "failed"}
    pairs = {r["key"]: r for r in _read_jsonl(pair_path) if done.get(r["key"], {}).get("pair")}
    _rewrite(gen_path, list(done.values()))
    _rewrite(pair_path, list(pairs.values()))
    return set(done)


def mine(roll: Any, rows: list[dict[str, Any]], out: Path, shard: int, run_meta: dict[str, Any]) -> int:
    """Run the rows this shard has not finished; the number that failed."""
    gen_path = out / f"generations-{shard:03d}.jsonl"
    pair_path = out / f"ftpo_pairs-{shard:03d}.jsonl"
    # The pair is written before the generation row that confirms it.
    done = committed(gen_path, pair_path)
    meta_keys = ("conv_id", "condition", "group", "source", "system", "wavs")
    failed = 0
    with gen_path.open("a") as gf, pair_path.open("a") as pf:
        for row in rows:
            key = conversation_key(row, run_meta["temperature"])
            if key in done:
                continue
            t0 = time.perf_counter()
            try:
                res, pair = roll.run(row)
            except Exception as exc:  # noqa: BLE001
                res, pair = {"status": "failed", "error": repr(exc)[:500]}, None
                failed += 1
            meta = {k: row[k] for k in meta_keys if k in row}
            if pair:
                pf.write(json.dumps({"key": key, **meta, **run_meta, **pair}, ensure_ascii=False) + "\n")
                pf.flush()
            gf.write(json.dumps({"key": key, **meta, **run_meta, **res, "pair": pair is not None,
                                 "duration_sec": round(time.perf_counter() - t0, 2)}, ensure_ascii=False) + "\n")
            gf.flush()
    return failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--input-jsonl", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--split", choices=("train", "heldout"), default="train",
                    help="heldout marks rollouts whose pairs must never be trained on")
    ap.add_argument("--temp", type=float)
    ap.add_argument("--max-steps", type=int, default=4096)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    from liquid_audio import LFM2AudioModel, LFM2AudioProcessor

    config = load_config(args.config)
    gen, protocol = config.generation, config.audio_protocol
    if args.temp is not None:
        gen.temperature = args.temp
    rows = [json.loads(line) for i, line in enumerate(args.input_jsonl.open()) if i % args.num_shards == args.shard]
    keys = {conversation_key(row, gen.temperature) for row in rows}
    if len(keys) != len(rows):
        raise ValueError(f"{args.input_jsonl} repeats a conversation and condition")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    identity = {
        "split": args.split, "model": str(args.model), "model_weights_sha256": weights_sha256(args.model),
        "config_sha256": file_sha256(args.config), "protocol": protocol.to_dict(), "temperature": gen.temperature,
        "max_steps": args.max_steps, "input_sha256": file_sha256(args.input_jsonl), "shard": args.shard,
        "num_shards": args.num_shards, "conversations": len(rows),
    }
    fingerprint = bind_run(args.output_dir / f"identity-{args.shard:03d}.json", identity)
    run_meta = {**{k: identity[k] for k in ("split", "model", "protocol", "temperature")}, "fingerprint": fingerprint}

    torch.manual_seed(3407 + args.shard)
    model = LFM2AudioModel.from_pretrained(args.model, device="cuda").eval()
    proc = LFM2AudioProcessor.from_pretrained(args.model, device="cuda").eval()
    failed = mine(Rollout(model, proc, gen, args.max_steps, protocol), rows, args.output_dir, args.shard, run_meta)
    if failed:
        sys.exit(f"{failed} of {len(rows)} conversations failed; run this shard again to retry them")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.open():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _rewrite(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)


if __name__ == "__main__":
    main()
