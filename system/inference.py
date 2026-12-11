import threading
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


import json
import os
from pathlib import Path
from typing import Any, Literal

#from google import genai
#from google.genai import types
from pydantic import BaseModel


class LLM:
    def __init__(self, model_path, max_new_tokens=800, prefill_chunk_size=1024, device=None):
        if device is None:                                   # auto: best available
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        dtype = torch.float32 if device == "cpu" else torch.float16   # fp16 is slow/poorly supported on CPU
        self.model_name = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, device="cpu")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype)
        self.model = self.model.to(device)
        self.max_new_tokens = max_new_tokens
        self.prefill_chunk_size = prefill_chunk_size   # prompt processed in chunks -> far less MPS memory (None = off)
        self.lock = threading.Lock()          # one model -> one generation at a time

    def generate(self, system, user):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.lock, torch.inference_mode():
            self._log_memory(f"before generate ({inputs.input_ids.shape[1]} prompt tokens)")
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False, prefill_chunk_size=self.prefill_chunk_size)
            new_tokens = out.detach().cpu()[0][inputs.input_ids.shape[1]:]
            del out, inputs
            if self.model.device.type == "mps":
                torch.mps.empty_cache()       # hand the freed buffers back, so they don't pile up between calls
            self._log_memory("after generate + empty_cache")
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def _log_memory(self, tag):
        if self.model.device.type == "mps":
            print(f"[MPS] {tag}: tensors={torch.mps.current_allocated_memory() / 2**30:.2f} GiB, "
                  f"driver total={torch.mps.driver_allocated_memory() / 2**30:.2f} GiB", flush=True)
