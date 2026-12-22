#!/usr/bin/env python3
"""
Persistent Qwen4 Official Tokenizer + ChatML + XML Tool-Call Bridge for FrankensteinHUD.
Runs warm on stdin/stdout JSON-lines (<0.3 ms latency) using weights/encoding_qwen4.py + tiktoken.
"""
import base64
from collections import OrderedDict
import hashlib
import io
import json
import math
import os
import re
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

def _default_weights_dir() -> Path:
    if env := os.environ.get("QWEN4_WEIGHTS"):
        return Path(env)
    if root := os.environ.get("FRANKENSTEIN_MODELS_DIR"):
        return Path(root) / "Qwen4-35B-A3B-MXFP4xFP8"
    return Path(__file__).resolve().parents[2] / "models" / "Qwen4-35B-A3B-MXFP4xFP8"


WEIGHTS_DIR = _default_weights_dir()
sys.path.insert(0, str(WEIGHTS_DIR))

import tiktoken
from tiktoken.load import load_tiktoken_bpe
import encoding_qwen4 as eq

# Official Qwen4-VL vision config constants (matching config.json & processor_config.json)
IMAGE_PAD_ID = 248056
PATCH_SIZE = 16
MERGE_SIZE = 2
TEMPORAL_PATCH = 2
MIN_IMAGE_PIXELS = 65536
MAX_IMAGE_PIXELS = int(os.environ.get("QWEN4_MAX_IMAGE_PIXELS", str(2048 * 2048)))
Q4V_MAGIC = 0x51345631  # "Q4V1"


def smart_resize(
    height: int,
    width: int,
    factor: int = PATCH_SIZE * MERGE_SIZE,
    min_pixels: int = MIN_IMAGE_PIXELS,
    max_pixels: int = MAX_IMAGE_PIXELS,
):
    """Exact Qwen2VLImageProcessor.smart_resize."""
    if min(height, width) <= 0:
        raise ValueError(f"invalid image dimensions {height}x{width}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"aspect ratio > 200 not supported ({width}x{height})")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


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
    """Exact Qwen2VLImageProcessor for Qwen4-VL:
    smart_resize (factor=32, BICUBIC), rescale /255, normalize (x-0.5)/0.5,
    temporal repeat pt=2, 2x2 merge-block patch order -> [gh*gw, 1536] fp16.
    """
    w, h = img.size
    rh, rw = smart_resize(h, w, factor=PATCH_SIZE * MERGE_SIZE)
    if (rw, rh) != (w, h):
        img = img.resize((rw, rh), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
    arr = (arr - 0.5) / 0.5
    # [H, W, 3] -> [3, H, W] -> temporal repeat [2, 3, H, W]
    arr = np.transpose(arr, (2, 0, 1))
    arr = np.stack([arr, arr], axis=0)
    gh = rh // PATCH_SIZE
    gw = rw // PATCH_SIZE
    # [gt=1, pt=2, C=3, gh//2, 2, 16, gw//2, 2, 16] -> [gt, gh//2, gw//2, 2, 2, C, pt, 16, 16]
    arr = arr.reshape(1, TEMPORAL_PATCH, 3, gh // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE, gw // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE)
    arr = np.transpose(arr, (0, 3, 6, 4, 7, 2, 1, 5, 8))
    patch_dim = 3 * TEMPORAL_PATCH * PATCH_SIZE * PATCH_SIZE  # 1536
    patches = np.ascontiguousarray(arr.reshape(gh * gw, patch_dim), dtype=np.float16)
    n_llm_toks = (gh // MERGE_SIZE) * (gw // MERGE_SIZE)
    return patches, (1, gh, gw, patch_dim), n_llm_toks


def write_q4v_file(path: str, image_entries):
    """Writes Q4V1 binary: u32 magic, u32 nImg, per image: u32 gt,gh,gw,patchDim + fp16 patches."""
    with open(path, "wb") as f:
        f.write(struct.pack("<II", Q4V_MAGIC, len(image_entries)))
        for patch_bytes, (gt, gh, gw, pdim) in image_entries:
            f.write(struct.pack("<IIII", gt, gh, gw, pdim))
            f.write(patch_bytes)


# Content-addressed LRU cache for preprocessed data: URL screenshots (avoids re-decoding & BICUBIC resizing
# 30-50 historical screenshots on every turn of a computer-use agent session!).
_PATCH_CACHE: "OrderedDict[tuple[int, bytes], tuple[bytes, tuple[int, int, int, int], int]]" = OrderedDict()
_PATCH_CACHE_BYTES = 0
_MAX_PATCH_CACHE_BYTES = 512 * 1024 * 1024  # 512 MiB (~50 full-res screenshots)


def preprocess_image_src_cached(src: str):
    global _PATCH_CACHE_BYTES
    is_data = src.startswith("data:")
    key = None
    if is_data:
        key = (len(src), hashlib.blake2b(src.encode("utf-8"), digest_size=16).digest())
        hit = _PATCH_CACHE.get(key)
        if hit is not None:
            _PATCH_CACHE.move_to_end(key)
            return hit
    pil_img = load_pil_image(src)
    patches, grid, n_llm = preprocess_image_to_patches(pil_img)
    patch_bytes = patches.tobytes()
    val = (patch_bytes, grid, n_llm)
    if key is not None and len(patch_bytes) <= _MAX_PATCH_CACHE_BYTES:
        while _PATCH_CACHE and _PATCH_CACHE_BYTES + len(patch_bytes) > _MAX_PATCH_CACHE_BYTES:
            _, evicted = _PATCH_CACHE.popitem(last=False)
            _PATCH_CACHE_BYTES -= len(evicted[0])
        _PATCH_CACHE[key] = val
        _PATCH_CACHE_BYTES += len(patch_bytes)
    return val


def _extract_image_src(part: dict):
    ptype = part.get("type")
    if ptype == "image_url":
        iu = part.get("image_url")
        if isinstance(iu, dict):
            return iu.get("url")
        if isinstance(iu, str):
            return iu
    if ptype == "image":
        for k in ("image", "url", "path"):
            if isinstance(part.get(k), str) and part[k]:
                return part[k]
        if isinstance(part.get("base64"), str) and part["base64"]:
            b64 = part["base64"]
            return b64 if b64.startswith("data:") else f"data:image/png;base64,{b64}"
        src = part.get("source")
        if isinstance(src, dict) and src.get("type") == "base64" and isinstance(src.get("data"), str):
            mt = src.get("media_type") or "image/png"
            return f"data:{mt};base64,{src['data']}"
        if isinstance(part.get("data"), str):
            mt = part.get("mimeType") or part.get("media_type") or "image/png"
            return f"data:{mt};base64,{part['data']}"
    return None


def load_tokenizer(wdir: Path):
    tc = json.loads((wdir / "tokenizer_config.json").read_text())
    ranks = load_tiktoken_bpe(str(wdir / "tiktoken.model"))
    known = {int(k): v["content"] for k, v in tc.get("added_tokens_decoder", {}).items()}
    special = {known.get(t, f"<|reserved_token_{t}|>"): t for t in range(len(ranks), len(ranks) + 276)}
    pat = tc["pretokenize_regex"]
    tk = tiktoken.Encoding(name="qwen4", pat_str=pat, mergeable_ranks=ranks, special_tokens=special)
    return tk


class TokAdapter:
    def __init__(self, tk):
        self.tk = tk

    def tokenize_segment(self, text: str, *, allow_special: bool = False):
        if allow_special:
            return self.tk.encode(text, allowed_special="all")
        return self.tk.encode(text, disallowed_special=())

    def decode(self, token_ids, **kwargs):
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return self.tk.decode(ids, errors="replace")


# Official Qwen4 XML tool-call regexes (matching weights/qwen4_detector.py)
_CALL_RE = re.compile(
    r"(?:<tool_call>\r?\n)?<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>(?:\r?\n</tool_call>)?",
    re.DOTALL,
)
_ARG_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)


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


def parse_xml_tool_call(xml_text: str, tools):
    m = _CALL_RE.search(xml_text.strip())
    if not m:
        return None
    name = m.group("name").strip()
    body = m.group("body").replace("\r\n", "\n")
    props = _tool_props(name, tools)
    args = {}
    for am in _ARG_RE.finditer(body):
        k = am.group("key").strip()
        args[k] = _decode_param(am.group("value"), props.get(k))
    return {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}


def normalize_messages(messages):
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        nm = dict(m)
        role = nm.get("role", "user")
        if role == "developer":
            role = "system"
        nm["role"] = role
        # Normalize content while preserving multimodal image parts
        content = nm.get("content")
        if content is None:
            nm["content"] = ""
        elif isinstance(content, list):
            parts = []
            has_img = False
            for p in content:
                if isinstance(p, str):
                    parts.append({"type": "text", "text": p})
                elif isinstance(p, dict):
                    src = _extract_image_src(p)
                    if src:
                        has_img = True
                        parts.append({"type": "image", "image": src})
                    elif p.get("type") == "text":
                        parts.append({"type": "text", "text": p.get("text", "")})
                    elif "text" in p:
                        parts.append({"type": "text", "text": str(p["text"])})
            if has_img:
                nm["content"] = parts
            else:
                nm["content"] = "\n".join(p.get("text", "") for p in parts)
        # Normalize assistant tool_calls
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
    return out


def harvest_image_sources(messages):
    srcs = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") == "image" and isinstance(p.get("image"), str):
                    srcs.append(p["image"])
    return srcs


def expand_image_pads(ids, per_image_counts):
    if not per_image_counts:
        return ids
    out = []
    img_idx = 0
    for tid in ids:
        if tid == IMAGE_PAD_ID and img_idx < len(per_image_counts):
            out.extend([IMAGE_PAD_ID] * per_image_counts[img_idx])
            img_idx += 1
        else:
            out.append(tid)
    return out


# Default on-manifold commitment seed injected right after <think> when GRIT SEED mode is active
THINK_START_ID = 248068
DEFAULT_THINK_SEED = (
    "Commit to solving the full problem rigorously: check math, shapes, and code carefully, "
    "never bail out to a simpler fallback, and finish reasoning cleanly before acting.\n"
)


def _resolve_think_seed(req_seed):
    if isinstance(req_seed, str):
        s = req_seed.strip()
        if not s or s.lower() in ("0", "false", "off", "none"):
            return ""
        return req_seed if req_seed.endswith("\n") else (req_seed + "\n")
    if isinstance(req_seed, bool):
        if not req_seed:
            return ""
        env_custom = os.environ.get("FRANKENSTEIN_THINK_SEED", "").strip()
        if env_custom and env_custom.lower() not in ("1", "true", "on", "0", "false", "off"):
            return env_custom if env_custom.endswith("\n") else (env_custom + "\n")
        return DEFAULT_THINK_SEED
    env_val = os.environ.get("FRANKENSTEIN_THINK_SEED", "").strip()
    if not env_val or env_val.lower() in ("0", "false", "off", "none"):
        return ""
    if env_val.lower() in ("1", "true", "on"):
        return DEFAULT_THINK_SEED
    return env_val if env_val.endswith("\n") else (env_val + "\n")


def main():
    tk = load_tokenizer(WEIGHTS_DIR)
    adapter = TokAdapter(tk)
    chat_enc = eq.Qwen4ChatEncoder(adapter)
    print(json.dumps({"ready": True}), flush=True)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")
            if op == "encode_chat":
                msgs = normalize_messages(req.get("messages", []))
                tools = req.get("tools") or None
                enable_thinking = req.get("enable_thinking", None)
                raw_effort = req.get("reasoning_effort", None)
                reasoning_effort = raw_effort.strip().lower() if isinstance(raw_effort, str) else None
                # Normalize synonyms to Qwen4's exact 4 native levels: ("off", "low", "high", "xhigh")
                if reasoning_effort in ("none", "disabled", "false", "0"):
                    reasoning_effort = "off"
                elif reasoning_effort == "minimal":
                    reasoning_effort = "low"
                elif reasoning_effort == "medium":
                    reasoning_effort = "high"
                elif reasoning_effort == "max":
                    reasoning_effort = "xhigh"
                # Resolve enable_thinking + reasoning_effort cleanly so Qwen4ChatEncoder never raises on conflicts
                if enable_thinking is False:
                    reasoning_effort = "off"
                elif enable_thinking is True:
                    if reasoning_effort in (None, "off"):
                        reasoning_effort = "high"
                elif reasoning_effort is None:
                    # Default to off unless caller requested thinking
                    reasoning_effort = "off"
                if reasoning_effort not in ("off", "low", "high", "xhigh"):
                    reasoning_effort = "high"
                starts_in_think = (reasoning_effort != "off")
                # Reorder consecutive tool results before harvesting images so image order matches emitted pads 1:1
                ordered_msgs = chat_enc._reorder_tool_results(msgs) if hasattr(chat_enc, "_reorder_tool_results") else msgs
                img_srcs = harvest_image_sources(ordered_msgs)
                image_entries = []
                per_image_counts = []
                for src in img_srcs:
                    patch_bytes, grid, n_llm = preprocess_image_src_cached(src)
                    image_entries.append((patch_bytes, grid))
                    per_image_counts.append(n_llm)
                try:
                    ids = chat_enc.render_tokens(
                        ordered_msgs,
                        tools,
                        add_generation_prompt=True,
                        enable_thinking=None,
                        reasoning_effort=reasoning_effort,
                        preserve_thinking=True,
                    )
                except Exception:
                    # Fallback safe ChatML render if exotic message shape
                    starts_in_think = False
                    parts = []
                    for m in ordered_msgs:
                        c = m.get("content", "")
                        if isinstance(c, list):
                            segs = []
                            for p in c:
                                if isinstance(p, dict) and p.get("type") == "image":
                                    segs.append("<|vision_start|><|image_pad|><|vision_end|>")
                                elif isinstance(p, dict):
                                    segs.append(str(p.get("text", "")))
                                else:
                                    segs.append(str(p))
                            c = "".join(segs)
                        parts.append(f"<|im_start|>{m['role']}\n{c}<|im_end|>\n")
                    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
                    ids = tk.encode("".join(parts), allowed_special="all")
                if per_image_counts:
                    ids = expand_image_pads(ids, per_image_counts)
                seed_text = _resolve_think_seed(req.get("think_seed", None))
                seed_toks_added = 0
                if starts_in_think and seed_text and ids and ids[-1] == THINK_START_ID:
                    seed_ids = tk.encode(seed_text, disallowed_special=())
                    ids = list(ids) + seed_ids
                    seed_toks_added = len(seed_ids)
                out_file = req["out_file"]
                with open(out_file, "wb") as bf:
                    bf.write(struct.pack(f"<{len(ids)}I", *ids))
                img_file = ""
                if image_entries and req.get("out_img_file"):
                    img_file = req["out_img_file"]
                    write_q4v_file(img_file, image_entries)
                resp = {
                    "ok": True,
                    "n_tokens": len(ids),
                    "img_file": img_file,
                    "n_vis_tokens": sum(per_image_counts),
                    "starts_in_think": starts_in_think,
                    "reasoning_effort": reasoning_effort,
                    "think_seed_tokens": seed_toks_added,
                }
            elif op == "encode_raw":
                ids = tk.encode(req.get("prompt", ""), allowed_special="all")
                out_file = req["out_file"]
                with open(out_file, "wb") as bf:
                    bf.write(struct.pack(f"<{len(ids)}I", *ids))
                resp = {"ok": True, "n_tokens": len(ids)}
            elif op == "decode":
                ids = req.get("ids", [])
                text = tk.decode(ids, errors="replace")
                resp = {"ok": True, "text": text}
            elif op == "parse_tool_call":
                parsed = parse_xml_tool_call(req.get("xml", ""), req.get("tools") or [])
                if parsed:
                    resp = {"ok": True, "name": parsed["name"], "arguments": parsed["arguments"]}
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
