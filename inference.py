import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_llm(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
    return tokenizer, model

def request_llm(model, tokenizer, prompt):

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=200
    )
    return outputs

if __name__ == "__main__":
    model_path = "Qwen/Qwen3.5-9B"
    prompt = "Explain how a neural network works."
    tokenizer, model = load_llm(model_path)
    output = request_llm(model, tokenizer, prompt)
    print(output)