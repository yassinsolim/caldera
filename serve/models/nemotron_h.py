"""The Nemotron-H / Nemotron-3 dialect: ChatML turns, `<think>` reasoning, and `<tool_call><function=...>` calls."""
from __future__ import annotations

import json

from serve import frontend
from serve.models import Dialect
from serve.util.text import IM_END, IM_START


class NemotronHTemplate:
    """Fallback ChatML renderer when a Nemotron-H / Nemotron-3 pack carries no Jinja chat_template."""

    source = "nemotron_h fallback template (serve/models/nemotron_h.py)"

    def render(self, messages, tools=None, add_generation_prompt=True, enable_thinking=True,
               preserve_thinking=True, **_):
        parts = []
        if tools:
            tool_defs = "\n".join(json.dumps({"type": "function", "function": t}, ensure_ascii=False) for t in tools)
            parts.append(f"{IM_START}system\n# Tools\n\nYou have access to the following functions:\n{tool_defs}{IM_END}\n")
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content") or ""
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if p.get("type") == "text")
            if role == "assistant":
                body = ""
                if preserve_thinking and (thought := m.get("reasoning_content")):
                    body += f"<think>\n{thought}\n</think>\n"
                body += content
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function", tc)
                    name = fn.get("name", "")
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {"raw": args}
                    params = "".join(
                        f"<parameter={k}>{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}</parameter>"
                        for k, v in (args.items() if isinstance(args, dict) else [])
                    )
                    body += f"\n<tool_call>\n<function={name}>\n{params}\n</function>\n</tool_call>"
                parts.append(f"{IM_START}assistant\n{body}{IM_END}\n")
            elif role == "tool":
                parts.append(f"{IM_START}user\n<tool_response>\n{content}\n</tool_response>{IM_END}\n")
            else:
                parts.append(f"{IM_START}{role}\n{content}{IM_END}\n")
        if add_generation_prompt:
            parts.append(f"{IM_START}assistant\n")
            parts.append("<think>\n" if enable_thinking is not False else "<think></think>\n")
        return "".join(parts)


class NemotronH(Dialect):
    name = "nemotron_h"
    stop_texts = (IM_END, "<|endoftext|>", "</s>")
    reasoning_close = "\n</think>\n\n"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
    grammar_bans_thinking = True
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": True,
        "supports_reasoning_effort": False,
        "supports_system_role": True,
        "supports_preserve_reasoning": True,
    }

    def template(self, source):
        if source and source.strip():
            return frontend.ChatTemplate(source)
        return NemotronHTemplate()

    def parser(self, thinking, tools, stream_tools=True):
        return frontend.OutputParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        return ""

    def forced_opening(self, name):
        return frontend.CALL_START + (f"\n<function={name}>\n" if name else "\n")
