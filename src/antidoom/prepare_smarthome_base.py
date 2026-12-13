"""Preserve approved English weights while aligning its native template with the trained plain-tool frame."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(source: Path, output: Path) -> dict:
    from jinja2 import Environment

    if output.exists() and any(output.iterdir()):
        raise ValueError("prepared model output must be empty")
    config = json.loads((source / "config.json").read_text())
    policy = json.loads((source / "interleave_policy.json").read_text())
    if (config["interleaved_n_text"], config["interleaved_n_audio"]) != (6, 12):
        raise ValueError("this preparation is only for the approved English6:12 model")
    if policy["interleave_policy"] != "fixed-6-12@1+const-lead@1;k=2":
        raise ValueError("unexpected English lead policy")
    original = (source / "chat_template.jinja").read_text()
    markers = ("<|tool_response_start|>", "<|tool_response_end|>")
    if any(original.count(marker) != 1 for marker in markers):
        raise ValueError("expected exactly one English tool-result wrapper pair")
    repaired = original.replace(markers[0], "").replace(markers[1], "")
    messages = [
        {"role": "system", "content": "You are Claire."},
        {"role": "system", "content": "Incoming event\n[{}]"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "<|tool_call_start|>[get_time()]<|tool_call_end|>"},
        {"role": "tool", "content": '[{"time": "12:00"}]'},
        {"role": "assistant", "content": "<|mixed_start|>"},
        {"role": "assistant", "content": "It is noon.<|text_end|>"},
    ]
    expected = (
        "<|startoftext|>"
        + "".join("<|im_start|>" + row["role"] + "\n" + row["content"] + "<|im_end|>\n" for row in messages)
        + "<|im_start|>assistant\n"
    )
    actual = (
        Environment()
        .from_string(repaired)
        .render(messages=messages, tools=[], bos_token="<|startoftext|>", add_generation_prompt=True)
    )
    if actual != expected:
        raise ValueError("repaired template does not match the verified plain ChatML training frame")
    if (source / "chat_template.json").exists():
        raise ValueError("ambiguous additional template source")
    shutil.copytree(source, output, dirs_exist_ok=True)
    (output / "chat_template.jinja").write_text(repaired)
    tokenizer = json.loads((source / "tokenizer_config.json").read_text())
    tokenizer["chat_template"] = repaired
    (output / "tokenizer_config.json").write_text(json.dumps(tokenizer, ensure_ascii=False, indent=2) + "\n")
    changed = {"chat_template.jinja", "tokenizer_config.json"}
    assets = [path for path in source.rglob("*") if path.is_file() and str(path.relative_to(source)) not in changed]
    if not all(digest(path) == digest(output / path.relative_to(source)) for path in assets):
        raise ValueError("prepared model changed weights or other source assets")
    report = {
        "source": str(source),
        "output": str(output),
        "tool_format": "plain",
        "weights_unchanged": True,
        "all_other_assets_unchanged": True,
        "model_weights_sha256": digest(source / "model.safetensors"),
        "original_template_sha256": digest(source / "chat_template.jinja"),
        "prepared_template_sha256": digest(output / "chat_template.jinja"),
        "changed_assets": sorted(changed),
        "rendered_training_frame_equal": True,
        "golden_cases": ["system", "incoming_event", "tool_result", "mixed_start", "speech_continuation"],
        "reason": "verified English SFT token row and evaluated ChatState path use plain tool-role JSON",
    }
    (output / "antidoom-preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output)), flush=True)


if __name__ == "__main__":
    main()
