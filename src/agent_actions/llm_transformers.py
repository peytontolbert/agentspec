from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import json
import os

from agent_actions.llm import LLMClient


def _extract_first_json_object(text: str) -> str:
    """
    Best-effort extraction of the first JSON object from model output.
    The runtime already retries on non-JSON; this just improves hit-rate.
    """
    s = text.strip()
    if not s:
        return s

    # Fast path: already valid JSON object
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return s
    except Exception:
        pass

    start = s.find("{")
    if start == -1:
        return s

    depth = 0
    for i in range(start, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = s[start : i + 1]
                try:
                    obj = json.loads(candidate)
                    if isinstance(obj, dict):
                        return candidate
                except Exception:
                    return candidate

    return s


@dataclass
class TransformersConfig:
    model_id: str = "meta-llama/Llama-3.2-3B"
    token: Optional[str] = None
    cache_dir: Optional[str] = "/data/checkpoints"
    max_new_tokens: int = 256
    temperature: float = 0.2
    top_p: float = 0.9
    do_sample: bool = False
    force_json: bool = True
    warmup: bool = True


class TransformersLLM(LLMClient):
    """
    Hugging Face Transformers-backed LLM client.

    Notes:
    - `meta-llama/Llama-3.2-3B` is gated; you may need to accept the license and use an HF token.
      See model page: https://huggingface.co/meta-llama/Llama-3.2-3B
    """

    def __init__(self, cfg: TransformersConfig) -> None:
        self.cfg = cfg

        # Import lazily so base install stays light.
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        token = cfg.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, token=token, cache_dir=cfg.cache_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model_id,
            token=token,
            cache_dir=cfg.cache_dir,
            device_map="auto",
            torch_dtype="auto",
        )

        # Some models don't define pad_token_id; use eos to avoid generate warnings.
        if getattr(self.tokenizer, "pad_token_id", None) is None and getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        if cfg.warmup:
            self._warmup()

    def _warmup(self) -> None:
        # Minimal warmup: one tiny generate to force weights -> device and kernels compile/cache.
        _ = self._generate_text("Warm up. Reply with '{}'.", max_new_tokens=1)

    def _format_prompt(self, messages: List[Dict[str, str]]) -> str:
        # Prefer model chat template when available (Llama chat models support it).
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(  # type: ignore[attr-defined]
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass

        parts: List[str] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            parts.append(f"{role.upper()}: {content}")
        parts.append("ASSISTANT:")
        return "\n".join(parts)

    def _generate_text(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        import torch  # type: ignore

        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        gen_kwargs: Dict[str, object] = {}
        if self.cfg.do_sample:
            gen_kwargs["temperature"] = self.cfg.temperature
            gen_kwargs["top_p"] = self.cfg.top_p

        gen = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens if max_new_tokens is not None else self.cfg.max_new_tokens,
            do_sample=self.cfg.do_sample,
            pad_token_id=getattr(self.tokenizer, "pad_token_id", None),
            eos_token_id=getattr(self.tokenizer, "eos_token_id", None),
            **gen_kwargs,
        )

        prompt_len = inputs["input_ids"].shape[-1]
        out_tokens = gen[0][prompt_len:]
        with torch.no_grad():
            text = self.tokenizer.decode(out_tokens, skip_special_tokens=True)
        return text.strip()

    def chat(self, messages: List[Dict[str, str]]) -> str:
        prompt = self._format_prompt(messages)
        out = self._generate_text(prompt)
        return _extract_first_json_object(out) if self.cfg.force_json else out


