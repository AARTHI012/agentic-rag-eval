"""One chat() function over two free backends: local Ollama, or any OpenAI-compatible free API.

Internal message format (backend-neutral):
  {"role": "system"|"user"|"assistant"|"tool", "content": str,
   "tool_calls": [{"id", "name", "arguments": dict}]   # assistant only
   "tool_call_id", "name"                               # tool only
  }
chat() returns {"content": str, "tool_calls": [{"id", "name", "arguments"}]}
"""
import json
import time

import config

_client = None


def chat(messages, tools=None):
    if config.LLM_BACKEND == "ollama":
        return _ollama(messages, tools)
    return _api(messages, tools)


def _ollama(messages, tools):
    import ollama

    msgs = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            msgs.append({
                "role": "assistant", "content": m.get("content") or "",
                "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                               for c in m["tool_calls"]],
            })
        elif m["role"] == "tool":
            msgs.append({"role": "tool", "tool_name": m.get("name", ""), "content": m["content"]})
        else:
            msgs.append({"role": m["role"], "content": m["content"]})

    kwargs = {"model": config.OLLAMA_MODEL, "messages": msgs, "options": {"temperature": 0}}
    if tools:
        kwargs["tools"] = tools
    r = ollama.chat(**kwargs)
    calls = [{"id": f"call_{i}", "name": tc.function.name, "arguments": dict(tc.function.arguments)}
             for i, tc in enumerate(r.message.tool_calls or [])]
    return {"content": r.message.content or "", "tool_calls": calls}


def _api(messages, tools):
    global _client
    from openai import OpenAI

    if _client is None:
        _client = OpenAI(base_url=config.API_BASE_URL, api_key=config.API_KEY or "missing")

    msgs = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            msgs.append({
                "role": "assistant", "content": m.get("content") or None,
                "tool_calls": [{"id": c["id"], "type": "function",
                                "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                               for c in m["tool_calls"]],
            })
        elif m["role"] == "tool":
            msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            msgs.append({"role": m["role"], "content": m["content"]})

    kwargs = {"model": config.API_MODEL, "messages": msgs, "temperature": 0}
    if tools:
        kwargs["tools"] = tools

    for attempt in range(4):  # free tiers rate-limit; back off and retry
        try:
            r = _client.chat.completions.create(**kwargs)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    msg = r.choices[0].message
    calls = []
    for tc in msg.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})
    return {"content": msg.content or "", "tool_calls": calls}
