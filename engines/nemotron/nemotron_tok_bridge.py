#!/usr/bin/env python3
"""
Persistent Nemotron-Labs Cascade-3-30B-A3B Official Tokenizer + ChatML + XML Tool-Call Bridge
for FrankensteinHUD. Runs warm on stdin/stdout JSON-lines (<0.3 ms latency).
"""
import json
import os
import re
import struct
import sys
from pathlib import Path

from jinja2 import Environment
from tokenizers import Tokenizer


def _default_weights_dir() -> Path:
    if env := os.environ.get("NEMOTRON_WEIGHTS"):
        return Path(env)
    sibling = Path(__file__).resolve().parent / "Nemotron-Labs-Cascade-3-30B-A3B-oQ4e"
    if (sibling / "tokenizer.json").exists():
        return sibling
    if root := os.environ.get("FRANKENSTEIN_MODELS_DIR"):
        return Path(root) / "Nemotron-Labs-Cascade-3-30B-A3B-oQ4e"
    return Path(__file__).resolve().parents[2] / "models" / "Nemotron-Labs-Cascade-3-30B-A3B-oQ4e"


WEIGHTS_DIR = _default_weights_dir()

# Official Cascade-3 XML tool-call regexes (<tool_call><function=name><parameter=k>v</parameter></function></tool_call>)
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


def load_jinja_template(wdir: Path):
    env = Environment(trim_blocks=True, lstrip_blocks=True)
    tpl_path = wdir / "chat_template.jinja"
    if tpl_path.exists():
        return env.from_string(tpl_path.read_text(encoding="utf-8"))
    tc = json.loads((wdir / "tokenizer_config.json").read_text(encoding="utf-8"))
    return env.from_string(tc["chat_template"])


def main():
    tk = Tokenizer.from_file(str(WEIGHTS_DIR / "tokenizer.json"))
    tpl = load_jinja_template(WEIGHTS_DIR)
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
                tools = req.get("tools") or []
                enable_thinking = req.get("enable_thinking", None)
                raw_effort = req.get("reasoning_effort", None)
                reasoning_effort = raw_effort.strip().lower() if isinstance(raw_effort, str) else None
                if enable_thinking is None:
                    enable_thinking = (reasoning_effort not in ("off", "none", "disabled", "false", "0"))
                try:
                    rendered = tpl.render(
                        messages=msgs,
                        tools=tools,
                        add_generation_prompt=True,
                        enable_thinking=bool(enable_thinking),
                        truncate_history_thinking=False,
                        render_tool_as_user=False,
                    )
                except Exception:
                    parts = []
                    for m in msgs:
                        parts.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n")
                    parts.append("<|im_start|>assistant\n<think>" if enable_thinking else "<|im_start|>assistant\n<think></think>")
                    rendered = "".join(parts)
                # Cascade-3 multi-turn guard: historical empty `<think></think>` blocks cause
                # Cascade-3 to emit `<|im_end|>` immediately after a trailing `<think>`.
                # Normalize ONLY the history prefix (unconditionally across enable_thinking modes!)
                # so toggling /thinking off <-> on preserves 100% KV prefix-cache identity.
                for _gen_sfx in (
                    "<|im_start|>assistant\n<think></think>",
                    "<|im_start|>assistant\n<think>",
                ):
                    if rendered.endswith(_gen_sfx):
                        _hist = rendered[: -len(_gen_sfx)].replace(
                            "<|im_start|>assistant\n<think></think>",
                            "<|im_start|>assistant\n<think>\n</think>",
                        )
                        rendered = _hist + _gen_sfx
                        break
                ids = tk.encode(rendered, add_special_tokens=False).ids
                out_file = req["out_file"]
                with open(out_file, "wb") as bf:
                    bf.write(struct.pack(f"<{len(ids)}I", *ids))
                resp = {"ok": True, "n_tokens": len(ids), "starts_in_think": bool(enable_thinking)}
            elif op == "encode_raw":
                ids = tk.encode(req.get("prompt", ""), add_special_tokens=False).ids
                out_file = req["out_file"]
                with open(out_file, "wb") as bf:
                    bf.write(struct.pack(f"<{len(ids)}I", *ids))
                resp = {"ok": True, "n_tokens": len(ids)}
            elif op == "decode":
                ids = req.get("ids", [])
                text = tk.decode(ids, skip_special_tokens=False)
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
