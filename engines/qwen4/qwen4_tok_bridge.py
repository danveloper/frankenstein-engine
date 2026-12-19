#!/usr/bin/env python3
"""
Persistent Qwen4 Official Tokenizer + ChatML + XML Tool-Call Bridge for FrankensteinHUD.
Runs warm on stdin/stdout JSON-lines (<0.3 ms latency) using weights/encoding_qwen4.py + tiktoken.
"""
import json
import os
import re
import struct
import sys
from pathlib import Path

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
        # Normalize content
        content = nm.get("content")
        if content is None:
            nm["content"] = ""
        elif isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, dict):
                    if p.get("type") == "text":
                        parts.append(p.get("text", ""))
                    elif "text" in p:
                        parts.append(str(p["text"]))
            nm["content"] = "\n".join(parts)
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
                reasoning_effort = req.get("reasoning_effort", None)
                # Default to off unless caller asked for reasoning_effort or enable_thinking=True
                if enable_thinking is None and reasoning_effort is None:
                    enable_thinking = False
                if reasoning_effort in ("minimal", "medium"):
                    reasoning_effort = "low" if reasoning_effort == "minimal" else "high"
                if reasoning_effort not in (None, "off", "low", "high", "xhigh"):
                    reasoning_effort = "low"
                try:
                    ids = chat_enc.render_tokens(
                        msgs,
                        tools,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                        reasoning_effort=reasoning_effort,
                        preserve_thinking=True,
                    )
                except Exception:
                    # Fallback safe ChatML render if exotic message shape
                    parts = []
                    for m in msgs:
                        parts.append(f"<|im_start|>{m['role']}\n{m.get('content','')}<|im_end|>\n")
                    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
                    ids = tk.encode("".join(parts), allowed_special="all")
                out_file = req["out_file"]
                with open(out_file, "wb") as bf:
                    bf.write(struct.pack(f"<{len(ids)}I", *ids))
                resp = {"ok": True, "n_tokens": len(ids)}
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
