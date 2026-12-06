"""vLLM engine wrapper shared by screening, baselines, training rollouts and evaluation.

Decoding follows the phase's frozen Decoding exactly. generation_config="vllm" stops vLLM from importing the
model's generation_config.json defaults (Qwen3 ships top_k=20, top_p=0.95, temperature=0.6); every sampling
parameter is then set explicitly and the effective values are recorded by effective_config().
"""

from __future__ import annotations

import os
from dataclasses import asdict

from boi.common import Phase, model_revision

THINK_END = "</think>"


class Engine:
    def __init__(self, phase: Phase, gpu_memory_utilization: float = 0.88, max_num_seqs: int = 512,
                 enable_sleep_mode: bool = False, model_path: str | None = None, seed: int = 0):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from transformers import AutoTokenizer
        from vllm import LLM

        self.phase = phase
        self.revision = model_revision(phase.model)
        self.tok = AutoTokenizer.from_pretrained(phase.model, revision=self.revision)
        self.llm = LLM(model=model_path or phase.model, revision=None if model_path else self.revision,
                       tokenizer=phase.model, tokenizer_revision=self.revision, dtype="bfloat16",
                       max_model_len=phase.decoding.max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       max_num_seqs=max_num_seqs, seed=seed, enable_sleep_mode=enable_sleep_mode,
                       generation_config="vllm")
        self.think_end_id = self.tok.convert_tokens_to_ids(THINK_END)

    # ------------------------------------------------------------------ prompts
    def chat_text(self, user_text: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=self.phase.thinking)

    def chat_ids(self, user_text: str) -> list[int]:
        return self.tok(self.chat_text(user_text), add_special_tokens=False)["input_ids"]

    def params(self, seed: int, n: int = 1, logprobs: int | None = None):
        from vllm import SamplingParams
        d = self.phase.decoding
        return SamplingParams(n=n, temperature=d.temperature, top_p=d.top_p, top_k=d.top_k, min_p=d.min_p,
                              repetition_penalty=d.repetition_penalty, presence_penalty=d.presence_penalty,
                              frequency_penalty=d.frequency_penalty, max_tokens=d.max_tokens, seed=seed,
                              logprobs=logprobs, skip_special_tokens=False)

    def effective_config(self) -> dict:
        """What vLLM will actually use: our params object, and the model-config defaults vLLM loaded."""
        p = self.params(seed=0)
        mc = self.llm.llm_engine.model_config
        try:
            gen_defaults = mc.get_diff_sampling_param()
        except Exception as e:  # noqa: BLE001
            gen_defaults = f"unavailable: {e}"
        sample_on = self.tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=True)
        sample_off = self.tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        return {"phase": asdict(self.phase), "revision": self.revision,
                "sampling_params": {k: getattr(p, k) for k in ("temperature", "top_p", "top_k", "min_p",
                                    "repetition_penalty", "presence_penalty", "frequency_penalty", "max_tokens")},
                "model_generation_defaults_applied": gen_defaults,
                "generation_config_mode": getattr(mc, "generation_config", None),
                "max_model_len": mc.max_model_len, "dtype": str(mc.dtype),
                "chat_template_thinking_on_tail": sample_on[-60:], "chat_template_thinking_off_tail": sample_off[-60:],
                "thinking_off_has_empty_think": "<think>\n\n</think>" in sample_off,
                "thinking_on_has_empty_think": "<think>\n\n</think>" in sample_on}

    # ------------------------------------------------------------------ generation
    def generate(self, requests: list[tuple[list[int], int]]):
        """requests: [(prompt_ids, seed)] -> list of vLLM CompletionOutput (n=1 each)."""
        outs = self.llm.generate([{"prompt_token_ids": p} for p, _ in requests],
                                 [self.params(seed=s) for _, s in requests], use_tqdm=False)
        return [o.outputs[0] for o in outs]

    def lengths(self, token_ids: list[int]) -> tuple[int, int]:
        """(reasoning tokens, final-answer tokens). Thinking off: reasoning = 0."""
        if not self.phase.thinking:
            return 0, len(token_ids)
        try:
            i = len(token_ids) - 1 - token_ids[::-1].index(self.think_end_id)
            return i + 1, len(token_ids) - i - 1
        except ValueError:
            return len(token_ids), 0
