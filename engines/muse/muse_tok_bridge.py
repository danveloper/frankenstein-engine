#!/usr/bin/env python3
"""
Persistent Muse Glimmer 1.5 Official Tokenizer + Jinja Chat Template + Vision Preprocessor
+ <atem:function_calls> Parser Bridge for FrankensteinHUD.
"""
import base64
import datetime
import io
import itertools
import json
import math
import os
import re
import struct
import sys
import urllib.request
from pathlib import Path

import jinja2
import numpy as np
from PIL import Image
from tokenizers import Tokenizer

def _default_model_dir() -> Path:
    if env := os.environ.get("MUSE_MODEL_DIR"):
        return Path(env)
    if root := os.environ.get("FRANKENSTEIN_MODELS_DIR"):
        return Path(root) / "Muse-Glimmer-1.5-30B-INT4"
    return Path(__file__).resolve().parents[2] / "models" / "Muse-Glimmer-1.5-30B-INT4"


MODEL_DIR = _default_model_dir()

BOS_ID = 200000
PATCH_TOK_ID = 200092
PATCH_SIZE = 14
MERGE_SIZE = 2
TEMPORAL_PATCH = 2
MAX_IMAGE_TOKENS = 4096


def get_aspect_ratio_preserving_size(height: int, width: int, patch_size: int = 28, max_tokens: int = MAX_IMAGE_TOKENS):
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    candidates = list(set(itertools.product(
        [math.floor(ideal_h), math.ceil(ideal_h)],
        [math.floor(ideal_w), math.ceil(ideal_w)],
    )))
    candidates = [(h, w) for h, w in candidates if h >= 1 and w >= 1 and h * w <= max_tokens]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    ph, pw = min(candidates, key=lambda g: abs(g[0] / g[1] - height / width))
    return ph * patch_size, pw * patch_size


def load_pil_image(src: str) -> Image.Image:
    if src.startswith("data:"):
        _, b64 = src.split(",", 1)
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if src.startswith("file://"):
        return Image.open(src[7:]).convert("RGB")
    if src.startswith("http://") or src.startswith("https://"):
        req = urllib.request.Request(src, headers={"User-Agent": "FrankensteinHUD/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return Image.open(io.BytesIO(r.read())).convert("RGB")
    return Image.open(src).convert("RGB")


def preprocess_image_to_patches(img: Image.Image):
    """Exact MuseGlimmerImageProcessor: aspect-preserving resize (multiple of 28),
    rescale /255, normalize (x-0.5)/0.5, temporal repeat pt=2, flatten to [gh*gw, 1176] fp16."""
    w, h = img.size
    rh, rw = get_aspect_ratio_preserving_size(h, w, PATCH_SIZE * MERGE_SIZE, MAX_IMAGE_TOKENS)
    if (rw, rh) != (w, h):
        img = img.resize((rw, rh), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    # [H, W, 3] -> [1, 3, H, W] -> repeat temporally to [2, 3, H, W]
    arr = np.transpose(arr, (2, 0, 1))  # [3, H, W]
    arr = np.stack([arr, arr], axis=0)  # [2, 3, H, W]
    gh = rh // PATCH_SIZE
    gw = rw // PATCH_SIZE
    # [gt=1, pt=2, C=3, gh, p=14, gw, p=14] -> [gt, gh, gw, pt, C, p, p] -> [gh*gw, 1176]
    arr = arr.reshape(1, TEMPORAL_PATCH, 3, gh, PATCH_SIZE, gw, PATCH_SIZE)
    arr = np.transpose(arr, (0, 3, 5, 1, 2, 4, 6))
    patches = np.ascontiguousarray(arr.reshape(gh * gw, TEMPORAL_PATCH * 3 * PATCH_SIZE * PATCH_SIZE), dtype=np.float16)
    n_llm_toks = (gh // MERGE_SIZE) * (gw // MERGE_SIZE)
    return patches, (1, gh, gw, 1), n_llm_toks


def write_musv_file(path: str, image_entries):
    """Writes MUSV binary: u32 magic, u32 nImg, per image: u32 gt,gh,gw,pf + fp16 patches."""
    with open(path, "wb") as f:
        f.write(struct.pack("<II", 0x4D555356, len(image_entries)))
        for patches, (gt, gh, gw, pf) in image_entries:
            f.write(struct.pack("<IIII", gt, gh, gw, pf))
            f.write(patches.tobytes())


# Official Muse Glimmer <atem:function_calls> parser
_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="(?P<name>[^"]+)"\s*>(?P<body>.*?)</atem:invoke>',
    re.DOTALL,
)
_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="(?P<key>[^"]+)"\s*>(?P<value>.*?)</atem:parameter>',
    re.DOTALL,
)


def _unescape_attr(s: str) -> str:
    return (s.replace("&quot;", '"').replace("&#39;", "'")
             .replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&"))


def _schema_type(schema):
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(x).lower() for x in direct if x != "null"), "null")
    for uk in ("anyOf", "oneOf"):
        choices = schema.get(uk)
        if isinstance(choices, list):
            types = [_schema_type(c) for c in choices]
            return next((t for t in types if t and t != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    return None


def _decode_param(raw: str, schema=None):
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        val = json.loads(raw)
    except Exception:
        return raw
    if kind == "integer":
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, float) and val.is_integer():
            return int(val)
        return raw
    if kind == "number":
        return val if isinstance(val, (int, float)) and not isinstance(val, bool) else raw
    if kind == "boolean":
        return val if isinstance(val, bool) else raw
    if kind == "object":
        return val if isinstance(val, dict) else raw
    if kind == "array":
        return val if isinstance(val, list) else raw
    return val


def _tool_props(fn_name: str, tools):
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if t.get("type") == "function" else t
        if isinstance(fn, dict) and fn.get("name") == fn_name:
            params = fn.get("parameters") or {}
            props = params.get("properties") or {}
            return props if isinstance(props, dict) else {}
    return {}


def parse_atem_tool_calls(xml_text: str, tools):
    calls = []
    for m in _INVOKE_RE.finditer(xml_text):
        name = _unescape_attr(m.group("name").strip())
        body = m.group("body")
        props = _tool_props(name, tools)
        args = {}
        for pm in _PARAM_RE.finditer(body):
            k = _unescape_attr(pm.group("key").strip())
            args[k] = _decode_param(pm.group("value"), props.get(k))
        calls.append({"name": name, "arguments": json.dumps(args, ensure_ascii=False)})
    return calls


def normalize_messages_and_extract_images(messages):
    """Normalizes OpenAI messages for Muse Glimmer's chat_template.jinja and extracts image URLs."""
    out = []
    image_srcs = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        nm = dict(m)
        role = nm.get("role", "user")
        if role == "developer":
            role = "system"
        nm["role"] = role

        content = nm.get("content")
        if content is None:
            nm["content"] = ""
        elif isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append({"type": "text", "text": p})
                elif isinstance(p, dict):
                    pt = p.get("type", "")
                    if pt in ("image_url", "image", "input_image"):
                        url = p.get("image_url")
                        if isinstance(url, dict):
                            url = url.get("url", "")
                        elif not url:
                            url = p.get("url", "") or p.get("image", "")
                        if isinstance(url, str) and url:
                            image_srcs.append(url)
                            parts.append({"type": "image"})
                    elif pt in ("text", "input_text", "output_text"):
                        parts.append({"type": "text", "text": p.get("text", "")})
                    elif "text" in p:
                        parts.append({"type": "text", "text": str(p["text"])})
            nm["content"] = parts

        # Deserialize assistant tool_calls arguments string -> dict (required by chat_template.jinja!)
        if role == "assistant" and isinstance(nm.get("tool_calls"), list):
            fixed_tcs = []
            for tc in nm["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = dict(tc.get("function") or {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {"raw": args}
                fn["arguments"] = args if isinstance(args, dict) else {}
                fixed_tcs.append({"type": "function", "function": fn, "id": tc.get("id", "")})
            nm["tool_calls"] = fixed_tcs

        out.append(nm)
    return out, image_srcs


from jinja2.ext import Extension


class _GenerationExtension(Extension):
    """Handles HuggingFace {% generation %}...{% endgeneration %} assistant-mask tags."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return body


def build_jinja_template(template_text: str):
    env = jinja2.Environment(
        trim_blocks=False,
        lstrip_blocks=False,
        extensions=["jinja2.ext.loopcontrols", _GenerationExtension],
    )

    def raise_exception(msg):
        raise ValueError(msg)

    def strftime_now(fmt):
        return datetime.datetime.now().strftime(fmt)

    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
    return env.from_string(template_text)


def main():
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tmpl = build_jinja_template((MODEL_DIR / "chat_template.jinja").read_text(encoding="utf-8"))
    print(json.dumps({"ready": True, "model": "muse-glimmer-1.5"}), flush=True)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")
            if op == "encode_chat":
                msgs, image_srcs = normalize_messages_and_extract_images(req.get("messages", []))
                tools = req.get("tools") or None
                enable_thinking = req.get("enable_thinking", None)
                raw_effort = req.get("reasoning_effort", None)
                re_effort = raw_effort.strip().lower() if isinstance(raw_effort, str) else None
                if enable_thinking is False or re_effort in ("off", "none", "disabled", "false", "0", "minimal"):
                    re_effort = "low"
                elif re_effort == "max":
                    re_effort = "xhigh"
                if re_effort not in ("low", "medium", "high", "xhigh"):
                    re_effort = "medium"

                rendered = tmpl.render(
                    messages=msgs,
                    tools=tools,
                    add_generation_prompt=True,
                    reasoning_effort=re_effort,
                )

                # Preprocess images (if any) and expand each <|patch|> placeholder to n_llm_toks copies!
                img_file_written = ""
                n_vis_toks = 0
                if image_srcs:
                    entries = []
                    counts = []
                    for src in image_srcs:
                        pil_img = load_pil_image(src)
                        patches, grid, n_llm = preprocess_image_to_patches(pil_img)
                        entries.append((patches, grid))
                        counts.append(n_llm)
                        n_vis_toks += n_llm
                    out_img = req.get("out_img_file") or (req["out_file"] + ".musv")
                    write_musv_file(out_img, entries)
                    img_file_written = out_img
                    # Replace each <|patch|> in order with n_llm copies of <|patch|>
                    parts = rendered.split("<|patch|>")
                    if len(parts) - 1 == len(counts):
                        rebuilt = [parts[0]]
                        for idx, cnt in enumerate(counts):
                            rebuilt.append("<|patch|>" * cnt)
                            rebuilt.append(parts[idx + 1])
                        rendered = "".join(rebuilt)

                # Encode with special tokens & prepend BOS (<|begin_of_text|>)
                enc = tok.encode(rendered, add_special_tokens=True)
                ids = list(enc.ids)
                if not ids or ids[0] != BOS_ID:
                    ids = [BOS_ID] + ids

                out_file = req["out_file"]
                with open(out_file, "wb") as bf:
                    bf.write(struct.pack(f"<{len(ids)}I", *ids))
                resp = {
                    "ok": True,
                    "n_tokens": len(ids),
                    "n_images": len(image_srcs),
                    "n_vis_tokens": n_vis_toks,
                    "img_file": img_file_written,
                }
            elif op == "encode_raw":
                enc = tok.encode(req.get("prompt", ""), add_special_tokens=True)
                ids = list(enc.ids)
                with open(req["out_file"], "wb") as bf:
                    bf.write(struct.pack(f"<{len(ids)}I", *ids))
                resp = {"ok": True, "n_tokens": len(ids)}
            elif op == "decode":
                text = tok.decode(req.get("ids", []), skip_special_tokens=False)
                resp = {"ok": True, "text": text}
            elif op == "parse_tool_call":
                calls = parse_atem_tool_calls(req.get("xml", ""), req.get("tools") or [])
                if calls:
                    resp = {"ok": True, "name": calls[0]["name"], "arguments": calls[0]["arguments"], "calls": calls}
                else:
                    resp = {"ok": False}
            elif op == "quit":
                break
            else:
                resp = {"ok": False, "error": f"unknown op {op}"}
        except Exception as e:
            resp = {"ok": False, "error": str(e)}
        print(json.dumps(resp, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
