"""Copy approved DC3 BF16 weights with the exact language-specific native template."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

CONTRACTS = {
    "en": ("d591f514b7809d1baedee1f704aed5784c1759a62de62797ff65ae0fb688fa55", 12, "fixed-6-12@1+const-lead@1;k=2"),
    "ja": ("841599a96553054edd9db25d3ac5de37a39d5a0de2eb1388fe986f30e92b2778", 9, "fixed-6-9@1+none"),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def qualify(template: str, language: str) -> dict:
    from jinja2 import Environment

    messages = [
        {"role": "system", "content": "Profile\nRelease 129"},
        {"role": "system", "content": "Incoming event\n[{}]"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "<|tool_call_start|>[get_time()]<|tool_call_end|>"},
        {"role": "tool", "content": '[{"time": "12:00"}]'},
        {"role": "assistant", "content": "<|mixed_start|>"},
        {"role": "assistant", "content": "It is noon.<|text_end|>"},
    ]
    compiled = Environment().from_string(template)

    def render(rows):
        return compiled.render(messages=rows, tools=[], bos_token="<|startoftext|>", add_generation_prompt=True)

    # Closed canonical history is supplied by ChatState; the catalog branch stays inactive.
    expected = (
        "<|startoftext|>"
        + "".join("<|im_start|>" + row["role"] + "\n" + row["content"] + "<|im_end|>\n" for row in messages)
        + "<|im_start|>assistant\n"
    )
    if render(messages) != expected:
        raise ValueError("native template differs from canonical trained history")
    if render(messages[:5]) != expected.split("<|im_start|>assistant\n<|mixed_start|>")[0] + "<|im_start|>assistant\n":
        raise ValueError("tool-return generation prefix differs")
    raw = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]
    raw_expected = ("<|startoftext|>" if language == "ja" else "") + "<|im_start|>user\nHello<|im_end|>\n"
    if language == "en":
        raw_expected += "<|im_start|>assistant\n<|mixed_start|><|im_end|>\n"
    raw_expected += "<|im_start|>assistant\nHi" + ("<|text_end|>" if language == "en" else "")
    raw_expected += "<|im_end|>\n<|im_start|>assistant\n"
    if render(raw) != raw_expected:
        raise ValueError("language-specific BOS/handoff behavior differs")
    return {
        "canonical_history": True,
        "tool_return_prefix": True,
        "language_specific_history": True,
        "catalog_injection": False,
        "cached_continuation": "caller strips leading BOS; BOS once per context",
    }


def prepare(source: Path, output: Path, language: str) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError("prepared output must be empty")
    template_path = Path(__file__).resolve().parents[2] / "dittopilot" / "templates" / f"dc3-{language}.jinja"
    expected_hash, n_audio, policy = CONTRACTS[language]
    if digest(template_path) != expected_hash:
        raise ValueError("native template hash differs from demo-owner handoff")
    config = json.loads((source / "config.json").read_text())
    if (config["interleaved_n_text"], config["interleaved_n_audio"]) != (6, n_audio):
        raise ValueError("unexpected interleave cadence")
    if json.loads((source / "interleave_policy.json").read_text())["interleave_policy"] != policy:
        raise ValueError("unexpected lead policy")
    if (source / "chat_template.json").exists():
        raise ValueError("ambiguous additional template asset")
    template = template_path.read_text()
    qualification = qualify(template, language)
    shutil.copytree(source, output, dirs_exist_ok=True)
    (output / "chat_template.jinja").write_bytes(template_path.read_bytes())
    tokenizer = json.loads((source / "tokenizer_config.json").read_text())
    tokenizer["chat_template"] = template
    (output / "tokenizer_config.json").write_text(json.dumps(tokenizer, ensure_ascii=False, indent=2) + "\n")
    changed = {"chat_template.jinja", "tokenizer_config.json"}
    assets = {str(p.relative_to(source)): digest(p) for p in source.rglob("*") if p.is_file()}
    for name, checksum in assets.items():
        if name not in changed and digest(output / name) != checksum:
            raise ValueError(f"non-template source asset changed: {name}")
    report = {
        "source": str(source),
        "language": language,
        "output": str(output),
        "weights_unchanged": True,
        "all_other_assets_unchanged": True,
        "changed_assets": sorted(changed),
        "source_assets_sha256": assets,
        "model_weights_sha256": assets["model.safetensors"],
        "original_template_sha256": assets["chat_template.jinja"],
        "prepared_template_sha256": digest(output / "chat_template.jinja"),
        "qualification": qualification,
    }
    (output / "antidoom-preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language", choices=CONTRACTS, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.language)), flush=True)


if __name__ == "__main__":
    main()
