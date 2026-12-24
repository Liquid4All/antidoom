"""Compare a freshly converted main GGUF with a reference one, carry the reference's deployment metadata
(funcforge catalog, chat template, ...) over to it, and check the bundle it is delivered in.

    gguf_main.py compare NEW.gguf REF.gguf
    gguf_main.py stamp NEW.gguf REF.gguf OUT.gguf LANGUAGES     # NEW's tensors, REF's key/values where NEW lacks them
    gguf_main.py require-source HF_DIR                          # fails unless every float weight is BF16 or FP32
    gguf_main.py verify MAIN.gguf OUTTYPE HF_DIR REF.gguf LANGUAGES RECEIPT.json
"""
import hashlib
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGUFValueType, GGUFWriter

COMPANIONS = ("mmproj", "vocoder", "tokenizer")
# llama.cpp's cadence when the vocoder GGUF names none.
DEFAULT_INTERLEAVE = (6, 12)


def kv(reader):
    out = {}
    for f in reader.fields.values():
        if f.name.startswith("GGUF."):
            continue
        out[f.name] = f
    return out


def value(field):
    t = field.types[0] if field.types else None
    if t == GGUFValueType.STRING:
        return bytes(field.parts[field.data[0]]).decode("utf-8", "replace")
    if t == GGUFValueType.ARRAY:
        sub = field.types[1]
        if sub == GGUFValueType.STRING:
            return [bytes(field.parts[i]).decode("utf-8", "replace") for i in field.data]
        return [field.parts[i].tolist()[0] for i in field.data]
    return field.parts[field.data[0]].tolist()[0]


def tensors(reader):
    return {t.name: t for t in reader.tensors}


def compare(new_p, ref_p):
    a, b = GGUFReader(new_p), GGUFReader(ref_p)
    ta, tb = tensors(a), tensors(b)
    print("tensors", len(ta), len(tb), "only_new", sorted(set(ta) - set(tb))[:5], "only_ref", sorted(set(tb) - set(ta))[:5])
    bad = [n for n in set(ta) & set(tb) if ta[n].tensor_type != tb[n].tensor_type or list(ta[n].shape) != list(tb[n].shape)]
    print("type/shape mismatch", len(bad), bad[:5])
    same = diff = 0
    for n in sorted(set(ta) & set(tb)):
        if hashlib.sha1(np.asarray(ta[n].data).tobytes()).digest() == hashlib.sha1(np.asarray(tb[n].data).tobytes()).digest():
            same += 1
        else:
            diff += 1
    print("identical tensor data", same, "different", diff)
    ka, kb = kv(a), kv(b)
    print("kv only_ref", sorted(set(kb) - set(ka)))
    print("kv only_new", sorted(set(ka) - set(kb)))
    print("kv value diffs", [k for k in set(ka) & set(kb) if k not in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges") and value(ka[k]) != value(kb[k])])


def stamp(new_p, ref_p, out_p, languages):
    a, b = GGUFReader(new_p), GGUFReader(ref_p)
    ka, kb = kv(a), kv(b)
    arch = value(ka["general.architecture"])
    w = GGUFWriter(out_p, arch)
    # Deployment metadata the converter does not write comes from the reference; so does the chat template,
    # which a shipped GGUF may carry in a revised form its HF checkpoint lacks.
    from_ref = {k for k in kb if k not in ka or k.startswith("funcforge.") or k == "tokenizer.chat_template"}
    merged = [(k, f) for k, f in ka.items() if k not in from_ref] + [(k, kb[k]) for k in sorted(from_ref)]
    for name, f in merged:
        if name in ("general.architecture", "general.languages"):
            continue
        t = f.types[0]
        v = value(f)
        if t == GGUFValueType.ARRAY:
            w.add_array(name, v)
        elif t == GGUFValueType.STRING:
            w.add_string(name, v)
        else:
            w.add_key_value(name, v, t)
    w.add_array("general.languages", languages.split(","))
    # Same tensor copy as gguf-py's gguf_new_metadata.py: the reader's data shape is already the raw layout.
    for t in a.tensors:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in a.tensors:
        w.write_tensor_data(t.data)
    w.close()
    print("stamped", out_p, "kv from reference", sorted(from_ref))


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_types(hf_dir):
    """The dtypes of a checkpoint's weights, from its safetensors headers."""
    types = Counter()
    for path in sorted(Path(hf_dir).glob("*.safetensors")):
        with open(path, "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        types.update(t["dtype"] for name, t in header.items() if name != "__metadata__")
    return types


def require_source(hf_dir):
    types = source_types(hf_dir)
    floats = {t for t in types if "F" in t}
    if not floats or not floats <= {"BF16", "F32"}:
        raise SystemExit(f"a Q8 main must come straight from BF16 or FP32; {hf_dir} holds {dict(types)}")
    print("source weights", dict(types))


def tensor_types(reader):
    return Counter(t.tensor_type.name for t in reader.tensors)


def verify(main_p, outtype, hf_dir, ref_p, languages, receipt_p):
    """Check a main GGUF with the companion files beside it, and write what was checked to `receipt_p`."""
    main, ref, folder = GGUFReader(main_p), kv(GGUFReader(ref_p)), Path(main_p).parent
    fields, types, problems = kv(main), tensor_types(main), []
    want = outtype.upper()
    if not types[want] or set(types) - {want, "F32"}:
        problems.append(f"main tensors are {dict(types)}, not {want} (and F32)")
    if "general.languages" not in fields or value(fields["general.languages"]) != languages.split(","):
        problems.append(f"general.languages is not {languages}")
    template = "tokenizer.chat_template"
    if template not in fields or template not in ref or value(fields[template]) != value(ref[template]):
        problems.append(f"the chat template is not {ref_p}'s")
    receipt = {"main": {"file": Path(main_p).name, "sha256": sha256(main_p), "tensor_types": dict(types)},
               "source": {"path": str(hf_dir), "dtypes": dict(source_types(hf_dir)),
                          "sha256": {p.name: sha256(p) for p in sorted(Path(hf_dir).glob("*.safetensors"))}},
               "languages": languages.split(","), "companions": {}}
    for kind in COMPANIONS:
        found = sorted(folder.glob(f"{kind}-*.gguf"))
        if len(found) != 1:
            problems.append(f"{len(found)} {kind}-*.gguf files")
            continue
        reader = GGUFReader(found[0])
        held = tensor_types(reader)
        receipt["companions"][kind] = {"file": str(found[0].resolve()), "sha256": sha256(found[0]),
                                       "tensor_types": dict(held)}
        # A converter keeps a few tensors it cannot quantize (convolutions) at F16; an F16 file is mostly F16.
        if want == "Q8_0" and held["F16"] > sum(held.values()) / 2:
            problems.append(f"{found[0].name} is an F16 file; name BF16, FP32 or Q8 companions with COMPANIONS")
        if kind == "vocoder":
            names = ("interleaved_n_text", "interleaved_n_audio")
            held_kv = kv(reader)
            cadence = [value(held_kv[n]) if n in held_kv else d for n, d in zip(names, DEFAULT_INTERLEAVE, strict=True)]
            config = json.loads((Path(hf_dir) / "config.json").read_text())
            trained = [config.get(n) for n in names]
            receipt["interleave"] = cadence
            if cadence != trained:
                problems.append(f"the vocoder interleaves {cadence}, the checkpoint {trained}")
    Path(receipt_p).write_text(json.dumps({**receipt, "problems": problems}, indent=2) + "\n")
    if problems:
        raise SystemExit("bundle check failed: " + "; ".join(problems))
    print("bundle checked:", receipt_p)


if __name__ == "__main__":
    {"compare": compare, "stamp": stamp, "require-source": require_source, "verify": verify}[sys.argv[1]](*sys.argv[2:])
