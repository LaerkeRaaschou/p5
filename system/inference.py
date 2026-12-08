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
    def __init__(self, model_path, max_new_tokens=800):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.float16)
        self.model = self.model.to("mps" if torch.backends.mps.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens
        self.lock = threading.Lock()          # one model -> one generation at a time

    def generate(self, system, user):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)            # Qwen3: skip <think> output
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.lock, torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        new_tokens = out[0][inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
