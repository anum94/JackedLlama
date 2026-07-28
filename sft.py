import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM
from trl import SFTTrainer

# 1. Check for Apple Silicon GPU
device = "mps" if torch.backends.mps.is_available() else "cpu"

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16)
model = model.to(device)

trainer = SFTTrainer(
    model=model,
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
