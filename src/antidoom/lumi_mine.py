"""Mine FTPO pairs from a native Lumi checkpoint answering spoken user turns (Lumi counterpart of audio_mine).

Each conversation is rolled out in the Lumi SFT frame (lumi_runtime): per user turn the model writes one assistant
turn; a tool call gets a plain tool-role result (``[{"status": "ok"}]`` unless the row supplies one) and another
assistant turn, up to eight tool rounds; a spoken reply is ``<|mixed_start|>`` followed by the 6:9 interleaved pass in
the same turn. The model's own replies, audio included, stay in the context for later turns. A row's callee events
come after the system prompt as system turns, each answered before the first user turn.

The spoken text of each reply is checked for inner repetition with the same detector and rejected-token rule as
audio_mine. A loop yields one pair: the context up to the loop-starting text token (the open assistant turn's items
after its header), that token as rejected, and alternatives from its top logprobs as chosen. A conversation stops at
its first loop.

Output files and fields match audio_mine (identity-*.json, generations-*.jsonl, ftpo_pairs-*.jsonl), so
scripts/audio/summarize_manifest.py and antidoom.collect_audio_pairs read them unchanged. Turn passes use the
audio_mine kinds: an assistant turn that is not spoken is a ``decision`` pass (shape tool / pass / text / end), a
tool result is a ``tool`` pass, a spoken turn is a ``speech`` pass.

    python -m antidoom.lumi_mine -c CONFIG --model CKPT --input-jsonl IN --output-dir OUT [--shard I --num-shards N]

Input rows: {"conv_id", "system", "callee": [event text], "wavs": [path per user turn], "condition", "split", ...}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from antidoom.audio_protocol import AudioProtocol, bind_run
from antidoom.config import GenerationConfig, load_config
from antidoom.generate import select_rejected_token_index_token_aware
from antidoom.lumi_runtime import (
    MIXED_START,
    VARIANT,
    Decoder,
    Frame,
    assistant_turn,
    file_sha256,
    item_to_json,
    resolve_checkpoint,
    user_audio,
)
from antidoom.repetition import find_inner_repetition
from antidoom.sampling import select_chosen_tokens
from antidoom.tokens import TokenState, decode_token

TOOL_RESULT = '[{"status": "ok"}]'
CHECK_EVERY = 32
REPETITION_DEFAULTS = {
    "min_repeats": 4,
    "max_period": 1024,
    "min_period": 1,
    "min_total_repeated": 60,
    "sample_len": 16,
    "sample_interval": 128,
}


def sample_text(logits, gen: GenerationConfig) -> int:
    """audio_mine's sampler (vLLM order: temperature, top-k, top-p, min-p); greedy at temperature 0."""
    import torch

    t = gen.temperature
    if not t or t <= 0:
        return int(logits.argmax())
    logits = logits / t
    k = gen.top_k
    if k and 0 < k < logits.numel():
        floor = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < floor, -float("inf"))
    probs = logits.softmax(-1)
    p = gen.top_p
    if p is not None and 0 < p < 1:
        sp, si = probs.sort(descending=True)
        drop = sp.cumsum(-1) - sp > p
        probs = probs.scatter(-1, si, sp.masked_fill(drop, 0))
    mp = gen.min_p
    if mp is not None and 0 < mp <= 1:
        probs = probs.masked_fill(probs < mp * probs.max(), 0)
    return int(torch.multinomial(probs / probs.sum(), 1))


class LumiRollout:
    def __init__(self, model, proc, gen: GenerationConfig, max_steps: int, protocol: AudioProtocol) -> None:
        self.model, self.proc, self.gen, self.max_steps, self.protocol = model, proc, gen, max_steps, protocol
        self.tok = proc.tokenizer
        self.dec = Decoder(model, protocol.audio_temperature, protocol.audio_top_k)
        self.tool_call_start = self.tok.convert_tokens_to_ids("<|tool_call_start|>")
        self.pass_ids = self.tok.encode("<pass>", add_special_tokens=False)
        self.n_logprobs = gen.top_logprobs if gen.top_logprobs and gen.top_logprobs > 0 else 20
        self.n_text = model.variant.interleaved_n_text
        self.n_audio = model.variant.interleaved_n_audio

    def classify(self, items: list) -> str:
        if not items:
            return "end"
        if items[0] == MIXED_START:
            return "speech"
        if items[0] == self.tool_call_start:
            return "tool"
        if [i for i in items if isinstance(i, int)][: len(self.pass_ids)] == self.pass_ids:
            return "pass"
        return "text"

    def top_logprobs(self, logits) -> list[tuple[str, float]]:
        import torch

        top = torch.topk(logits.log_softmax(-1), self.n_logprobs)
        return list(zip(self.tok.convert_ids_to_tokens(top.indices.tolist()), top.values.tolist(), strict=True))

    def loop(self, ids: list[int]) -> dict[str, Any] | None:
        state = TokenState("")
        state.append(self.tok.convert_ids_to_tokens(ids), {})
        detected, h = find_inner_repetition(state.text, **{**REPETITION_DEFAULTS, **self.gen.repetition})
        if not detected or h is None:
            return None
        return {"hit": h, "state": state, "ids": list(ids)}

    def text(self, items: list) -> str:
        return self.tok.decode([i for i in items if isinstance(i, int)], skip_special_tokens=False)

    def turn(self, frame: Frame):
        import torch

        with torch.no_grad():
            latent, cache = self.dec.prefill(frame.chat)
            return assistant_turn(
                self.dec,
                latent,
                cache,
                sample_text=lambda logits: sample_text(logits, self.gen),
                top_logprobs=self.top_logprobs,
                classify=self.classify,
                max_steps=self.max_steps,
                n_text=self.n_text,
                n_audio=self.n_audio,
                check_loop=self.loop,
                check_every=CHECK_EVERY,
            )

    def pair(self, turn) -> dict[str, Any] | None:
        found = turn.loop
        h, state, ids = found["hit"], found["state"], found["ids"]
        idx = select_rejected_token_index_token_aware(state, h.start, h.repeat_start, h.end, ids)
        if idx is None or idx not in turn.logprobs:
            return None
        rejected_raw = state.token_strings[idx]
        g = self.gen
        chosen_raw, chosen_dec = select_chosen_tokens(
            turn.logprobs[idx],
            rejected_token=rejected_raw,
            temperature=g.temperature,
            min_p=g.chosen_min_p if g.chosen_min_p is not None else g.min_p,
            top_k=g.chosen_top_k,
            max_tokens=g.chosen_max_tokens,
            min_decoded_chars=(
                g.skip_decoded_shorter_than if g.skip_decoded_shorter_than is not None else g.chosen_min_decoded_chars
            ),
            require_alnum=g.chosen_require_alnum,
            skip_raw_token_substrings=g.chosen_skip_raw_token_substrings,
        )
        if not chosen_raw:
            return None
        cut = turn.speech_positions[idx]
        return {
            "prefix": [item_to_json(i) for i in turn.items[:cut]],
            "rejected_id": ids[idx],
            "rejected_decoded": decode_token(rejected_raw),
            "multi_chosen_decoded": chosen_dec,
            "multi_chosen_id": self.tok.convert_tokens_to_ids(chosen_raw),
            "generation_before": "".join(decode_token(t) for t in state.token_strings[:idx]),
            "repetition": {"period": h.period, "repeats": h.repeats, "snippet": h.snippet, "rejected_token_index": idx},
        }

    def run(self, row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        frame = Frame(self.proc)
        # Everything added later follows the chat's device and the float input's dtype (ChatBuilder.add_*).
        frame.chat.to(self.model.codebook_offset.device, next(self.model.parameters()).dtype)
        if row["system"]:
            frame.text_turn("system", row["system"])
        turns: list[dict[str, Any]] = []
        inputs = (
            [(item["kind"], item["value"]) for item in row["inputs"]]
            if "inputs" in row
            else [("event", e) for e in row.get("callee") or []] + [("wav", p) for p in row["wavs"]]
        )

        def stop(reason: str | None, loop: bool = False, **extra):
            out = {"turns": _strip(turns), "loop": loop, **extra}
            if reason:
                out["stopped"] = reason
            return out

        for ti, (kind, value) in enumerate(inputs):
            passes: list[dict[str, Any]] = []
            turns.append({kind: value, "passes": passes})
            if kind == "event":
                frame.text_turn("system", value)
            else:
                wav, trace = user_audio(value)
                frame.user_audio(wav)
                turns[-1]["input_audio"] = trace
            for rnd in range(self.protocol.max_tool_rounds + 1):
                frame.open_assistant()
                turn = self.turn(frame)
                if turn.kind == "speech" and turn.loop is None and not turn.budget:
                    turn.loop = self.loop(turn.speech_ids)
                if turn.kind != "speech":
                    frame.add_items(turn.items)
                    frame.close()
                    passes.append(
                        {
                            "kind": "decision",
                            "shape": "budget" if turn.budget else turn.kind,
                            "seg": [item_to_json(i) for i in turn.items],
                            "text": self.text(turn.items),
                        }
                    )
                    if turn.budget:
                        return stop("decision_budget"), None
                    if turn.kind == "tool" and rnd == self.protocol.max_tool_rounds:
                        return stop("tool_budget"), None
                    if turn.kind == "tool":
                        payload = row.get("tool_results", {}).get(str(ti), {}).get(str(rnd), TOOL_RESULT)
                        frame.text_turn("tool", self.protocol.tool_text(payload))
                        passes.append({"kind": "tool", "text": payload})
                        continue
                    break
                summary = {
                    "kind": "speech",
                    "text": self.text(turn.items),
                    "audio_frames": turn.frames,
                    "cut": turn.budget and turn.loop is None,
                }
                if turn.loop is not None:
                    pair = self.pair(turn)
                    if pair:
                        pair.update({"turn_index": ti, "context_turns": json.loads(json.dumps(turns))})
                    passes.append(summary)
                    return stop(None, loop=True, loop_turn=ti), pair
                if turn.budget:
                    passes.append(summary)
                    return stop("speech_budget"), None
                frame.add_items(turn.items)
                frame.close()
                passes.append({**summary, "seg": [item_to_json(i) for i in turn.items]})
                break
        return stop(None), None


def _strip(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "passes": [{k: v for k, v in p.items() if k != "seg"} for p in t["passes"]],
            **({"input_audio": t["input_audio"]} if "input_audio" in t else {}),
        }
        for t in turns
    ]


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", type=Path, required=True)
    ap.add_argument("--model", required=True, help="native Lumi checkpoint: model.pt or its directory")
    ap.add_argument("--input-jsonl", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--temp", type=float)
    ap.add_argument("--max-steps", type=int, default=4096)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-tool-rounds", type=int, default=8)
    # assistant-eval's lumi profiles (lumi_lfm25_bi_dm3_{ja,en}.toml) sample audio at 1.0 / top-k 4
    ap.add_argument("--audio-temperature", type=float, default=1.0)
    ap.add_argument("--audio-top-k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--variant", default=VARIANT)
    args = ap.parse_args()

    import torch

    from antidoom.lumi_runtime import load_model

    gen = load_config(args.config).generation
    if args.temp is not None:
        gen.temperature = args.temp
    protocol = AudioProtocol("plain", args.max_tool_rounds, args.audio_temperature, args.audio_top_k, args.seed)
    torch.manual_seed(args.seed)
    ckpt = resolve_checkpoint(args.model)
    model, proc = load_model(ckpt, variant=args.variant)
    roll = LumiRollout(model, proc, gen, args.max_steps, protocol)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    identity = {
        "runtime": "lumi",
        "variant": args.variant,
        "liquid_omni_eval": os.environ.get("LUMI_OMNI_EVAL_COMMIT") or None,
        "model": str(Path(args.model).resolve()),
        "model_weights_sha256": file_sha256(ckpt),
        "input_sha256": file_sha256(args.input_jsonl),
        "config_sha256": file_sha256(args.config),
        "protocol": protocol.to_dict(),
        "temperature": gen.temperature,
        "max_steps": args.max_steps,
        "num_shards": args.num_shards,
    }
    fingerprint = bind_run(args.output_dir / f"identity-{args.shard:03d}.json", identity)
    gen_path = args.output_dir / f"generations-{args.shard:03d}.jsonl"
    pair_path = args.output_dir / f"ftpo_pairs-{args.shard:03d}.jsonl"
    # A key is done once its generation row is committed; the pair is written first, so a crash between the two
    # re-runs the conversation and the reader keeps the last pair per key.
    done = {r["key"] for r in _read_jsonl(gen_path) if r.get("status") != "failed"}
    rows = [json.loads(line) for i, line in enumerate(args.input_jsonl.open()) if i % args.num_shards == args.shard]
    meta_keys = ("conv_id", "condition", "group", "source", "system", "wavs", "split", "language")
    run_meta = {
        "runtime": "lumi",
        "model": str(args.model),
        "temperature": gen.temperature,
        "protocol": protocol.to_dict(),
        "fingerprint": fingerprint,
    }
    failures = 0
    with gen_path.open("a") as gf, pair_path.open("a") as pf:
        for row in rows:
            key = f"{row['conv_id']}|{row.get('condition', '')}|t{gen.temperature}"
            if key in done:
                continue
            t0 = time.perf_counter()
            torch.manual_seed(args.seed + int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little"))
            try:
                res, pair = roll.run(row)
            except Exception as exc:  # noqa: BLE001
                res, pair = {"status": "failed", "error": repr(exc)[:500]}, None
                failures += 1
            meta = {k: row[k] for k in meta_keys if k in row}
            if pair:
                pf.write(json.dumps({"key": key, **meta, **run_meta, **pair}, ensure_ascii=False) + "\n")
                pf.flush()
            gf.write(
                json.dumps(
                    {
                        "key": key,
                        **meta,
                        **run_meta,
                        **res,
                        "pair": pair is not None,
                        "duration_sec": round(time.perf_counter() - t0, 2),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            gf.flush()
    if failures:
        raise RuntimeError(f"{failures} rollouts failed; inspect {gen_path}")


if __name__ == "__main__":
    main()
