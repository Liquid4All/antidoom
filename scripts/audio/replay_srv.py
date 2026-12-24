"""Replay scripted user-audio conversations against llama-liquid-audio-server, following the
pass sequence of denso-demo's ConversationEngine (src/core/conversation.cpp):

  decision pass  (text only, decision_turn, only messages the server has not seen)
    -> tool call: answer [{"status": "ok"}] and decide again. The conversation ends
       right after a turn's last allowed result (AudioProtocol.max_tool_rounds)
    -> <|mixed_start|>: speech pass (text+audio, no messages, continues the resident context)
    -> anything else: plain text reply

The server keeps the conversation in its KV cache, so each later turn sees the model's own
replies. A conversation stops at its first looping reply.

    replay_srv.py MANIFEST TEXT_JSONL OUT_JSONL PORTS(comma-separated)
"""
import base64
import json
import os
import re
import sys
import threading
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from loopscore import is_loop

from antidoom.audio_protocol import TOOL_RESULT, AudioProtocol

MAX_TOKENS = 4096
# The server samples the audio itself, at the protocol's values.
PROTOCOL = AudioProtocol(tool_format=os.environ.get("TOOL_FORMAT", "plain"))
SAMPLES_PER_AUDIO_STEP = 1920
BUDGET_HIT = 0.97
SPEECH_CUT_S = 100
SAVE_AUDIO = os.environ.get("SAVE_AUDIO_DIR")
GUARD = os.environ.get("GUARD") == "1"
TOOL_RE = re.compile(r"^\s*\[\s*[A-Za-z_][\w.]*\(.*\)\s*\]\s*$", re.DOTALL)


class RepetitionGuard:
    """Port of denso-orin-demo's inference::RepetitionGuard (src/inference/repetition.hpp):
    a block of up to 256 tokens repeated verbatim right after itself, for one whole copy and
    at least 28 tokens. Streamed text deltas stand in for tokens."""

    MAX_PERIOD = 256
    MIN_REPEAT = 9 * 3 + 1

    def __init__(self):
        self.tokens, self.positions, self.runs = [], [], [0] * self.MAX_PERIOD

    def loop_with(self, token):
        n = len(self.tokens)
        for p in range(1, min(n, self.MAX_PERIOD) + 1):
            if self.tokens[n - p] != token:
                continue
            repeated = self.runs[p - 1] + 1
            if repeated >= max(p, self.MIN_REPEAT):
                return p, self.positions[n + 1 - repeated]
        return None

    def push(self, token, position):
        n = len(self.tokens)
        for p in range(1, self.MAX_PERIOD + 1):
            self.runs[p - 1] = self.runs[p - 1] + 1 if p <= n and self.tokens[n - p] == token else 0
        self.tokens.append(token)
        self.positions.append(position)


def stream(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps({**body, "stream": True}).encode(), {"Content-Type": "application/json"})
    text, audio_samples, text_steps, pcm = "", 0, 0, bytearray()
    guard = RepetitionGuard() if GUARD and "audio" in body["modalities"] else None
    caught, finished, closed = None, False, False
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                closed = True
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError(obj["error"].get("message"))
            finished = finished or bool(obj["choices"][0].get("finish_reason"))
            d = obj["choices"][0].get("delta") or {}
            if caught:
                # The server does not stop on a client disconnect and leaks the rest into the next
                # request, so drain the stream; only what streamed before the cut counts as heard.
                continue
            if d.get("content"):
                if guard:
                    hit = guard.loop_with(d["content"])
                    if hit:
                        caught = {"period": hit[0], "from": hit[1], "text_at_cut": len(text), "audio_s_at_cut": audio_samples / 24000}
                        continue
                    guard.push(d["content"], len(text))
                text += d["content"]
                text_steps += 1
            a = d.get("audio") or {}
            if a.get("data"):
                chunk = base64.b64decode(a["data"])
                audio_samples += len(chunk) // 2
                if SAVE_AUDIO:
                    pcm += chunk
    if not (finished and closed):
        raise RuntimeError("the stream ended before its closing chunk")
    # The server always reports finish_reason "stop"; a pass that used its whole step budget
    # (one step per text token or audio frame) was cut off, not finished.
    # The speech pass is also cut near 109 s of audio regardless of max_tokens; non-looping replies stay under 50 s.
    steps = text_steps + audio_samples / SAMPLES_PER_AUDIO_STEP
    cut = steps >= BUDGET_HIT * body["max_tokens"] or audio_samples >= SPEECH_CUT_S * 24000
    finish = "repetition" if caught else "length" if cut else "stop"
    if caught:
        return text[: caught["from"]], audio_samples, finish, bytes(pcm), caught
    return text.removesuffix("<|im_end|>"), audio_samples, finish, bytes(pcm), None


def save_wav(name, pcm):
    path = Path(SAVE_AUDIO) / f"{name}.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(pcm)
    return str(path)


def run_conv(port, row, system):
    history = [{"role": "system", "content": system}]
    synced, needs_reset = 0, True
    turns, stopped = [], None
    inputs = [("event", e) for e in row.get("callee") or []] + [("wav", p) for p in row["wavs"]]
    for kind, value in inputs:
        if kind == "event":
            history.append({"role": "system", "content": value})
        else:
            b64 = base64.b64encode(Path(value).read_bytes()).decode()
            history.append({"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}]})
        passes, reply, loop = [], "", False
        for _ in range(PROTOCOL.max_tool_rounds):
            msgs = history[0 if needs_reset else synced:]
            text, samples, finish, _, _ = stream(port, {"messages": msgs, "modalities": ["text"], "decision_turn": True,
                                                  "reset_context": needs_reset, "max_tokens": MAX_TOKENS})
            needs_reset = False
            history.append({"role": "assistant", "content": text})
            synced = len(history)
            passes.append({"kind": "decision", "text": text, "finish": finish, "audio_s": samples / 24000})
            if finish != "stop":
                loop = True
                needs_reset = True
                break
            if samples == 0 and ("<|tool_call_start|>" in text or TOOL_RE.match(text)):
                if "<|tool_call_start|>" not in text:
                    history[-1]["content"] = f"<|tool_call_start|>{text.strip()}<|tool_call_end|>"
                history.append({"role": "tool", "content": PROTOCOL.tool_text(TOOL_RESULT)})
                continue
            if text.strip() == "<|mixed_start|>" and samples == 0:
                stext, ssamples, sfinish, spcm, caught = stream(port, {"messages": [], "modalities": ["text", "audio"],
                                                         "reset_context": False, "max_tokens": MAX_TOKENS})
                passes.append({"kind": "speech", "text": stext, "finish": sfinish, "audio_s": ssamples / 24000})
                if caught:
                    passes[-1]["guard"] = caught
                if SAVE_AUDIO:
                    passes[-1]["wav"] = save_wav(f"{row['conv_id']}__{row['condition']}__t{len(turns)}", spcm)
                if stext.strip():
                    history[-1]["content"] = stext
                synced = len(history)
                reply = stext
                if sfinish == "repetition":
                    # The demo keeps the reply up to the loop and replays history next turn.
                    history[-1]["content"] = stext
                    needs_reset = True
                elif sfinish != "stop":
                    needs_reset = True
                    loop = True
            else:
                reply = text
            break
        else:
            stopped = "tool_rounds"
        loop = loop or bool(is_loop(reply))
        guarded = any(p.get("guard") for p in passes)
        turns.append({"reply": reply, "loop": loop, "guard": guarded, "passes": passes})
        # Without the guard a conversation ends at its first loop; with it, like the demo, it goes on.
        if stopped or (loop and not GUARD):
            break
    return {"conv_id": row["conv_id"], "group": row["group"], "source": row.get("source"), "condition": row["condition"],
            "loop": any(t["loop"] for t in turns), "guard": any(t["guard"] for t in turns), "stopped": stopped,
            "protocol": PROTOCOL.to_dict(), "turns": turns}


def wait_ready(port, timeout=600):
    import time
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5)
            return
        except urllib.error.HTTPError:
            return
        except Exception:  # noqa: BLE001
            time.sleep(5)


def main():
    manifest, text_path, out_path, ports = sys.argv[1:5]
    rows = [json.loads(line) for line in open(manifest)]
    systems = {json.loads(line)["conv_id"]: json.loads(line)["system"] for line in open(text_path)}
    done = set()
    if Path(out_path).exists():
        done = {(r["conv_id"], r["condition"]) for r in map(json.loads, open(out_path))}
    todo = [r for r in rows if (r["conv_id"], r["condition"]) not in done]
    port_list = ports.split(",")
    lock = threading.Lock()
    out = open(out_path, "a")

    def worker(i):
        port = port_list[i]
        for r in todo[i :: len(port_list)]:
            # The server is restarted by its supervisor loop after a crash; retry from scratch.
            for attempt in range(3):
                try:
                    res = run_conv(port, r, systems[r["conv_id"]])
                    break
                except Exception as e:  # noqa: BLE001
                    res = {"conv_id": r["conv_id"], "group": r["group"], "condition": r["condition"], "loop": None,
                           "error": repr(e)[:500], "attempts": attempt + 1, "turns": []}
                    wait_ready(port)
            with lock:
                out.write(json.dumps(res, ensure_ascii=False) + "\n")
                out.flush()
                print(port, r["conv_id"], r["condition"], res["loop"], flush=True)

    with ThreadPoolExecutor(len(port_list)) as ex:
        list(ex.map(worker, range(len(port_list))))


if __name__ == "__main__":
    main()
