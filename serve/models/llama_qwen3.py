"""Generic dense GQA transformer dialect (Llama-3, Qwen3, Qwen2.5, Mistral, Phi-4)."""
from __future__ import annotations

from serve import frontend
from serve.models import Dialect
from serve.util.text import IM_END


class LlamaQwen3(Dialect):
    name = "llama_qwen3"
    stop_texts = (IM_END, "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|end|>", "</s>")
    reasoning_close = "\n</think>\n\n"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": True,
        "supports_reasoning_effort": False,
        "supports_system_role": True,
        "supports_preserve_reasoning": False,
    }

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return frontend.OutputParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        return ""

    def forced_opening(self, name):
        return frontend.CALL_START + (f"\n<function={name}>\n" if name else "\n")
