"""Compare a freshly converted main GGUF with a reference one, and optionally carry the reference's
deployment metadata (funcforge catalog, languages, ...) over to it.

    gguf_main.py compare NEW.gguf REF.gguf
    gguf_main.py stamp NEW.gguf REF.gguf OUT.gguf     # NEW's tensors, REF's key/values where NEW lacks them
"""
import hashlib
import sys

import numpy as np
from gguf import GGUFReader, GGUFValueType, GGUFWriter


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


def stamp(new_p, ref_p, out_p):
    a, b = GGUFReader(new_p), GGUFReader(ref_p)
    ka, kb = kv(a), kv(b)
    arch = value(ka["general.architecture"])
    w = GGUFWriter(out_p, arch)
    # Deployment metadata the converter does not write comes from the reference; so does the chat template,
    # which a shipped GGUF may carry in a revised form its HF checkpoint lacks.
    from_ref = {k for k in kb if k not in ka or k.startswith("funcforge.") or k in ("general.languages", "tokenizer.chat_template")}
    merged = [(k, f) for k, f in ka.items() if k not in from_ref] + [(k, kb[k]) for k in sorted(from_ref)]
    for name, f in merged:
        if name == "general.architecture":
            continue
        t = f.types[0]
        v = value(f)
        if t == GGUFValueType.ARRAY:
            w.add_array(name, v)
        elif t == GGUFValueType.STRING:
            w.add_string(name, v)
        else:
            w.add_key_value(name, v, t)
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


if __name__ == "__main__":
    {"compare": compare, "stamp": stamp}[sys.argv[1]](*sys.argv[2:])
