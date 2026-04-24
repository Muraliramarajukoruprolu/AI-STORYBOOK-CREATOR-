import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments
)
from peft import LoraConfig
from trl import SFTTrainer

# =========================================================
# FAST CONFIG (CPU / LOW VRAM)
# =========================================================
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
OUTPUT_DIR = "trained_story_model_fast"

EPOCHS = 1
BATCH_SIZE = 1
GRAD_ACCUM = 4
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 256

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================================
# TOKENIZER
# =========================================================
print("🔹 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.model_max_length = MAX_SEQ_LENGTH

# =========================================================
# MODEL (FIXED)
# =========================================================
print("🔹 Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32   # SAFE for CPU
)

# Move model to device (IMPORTANT FIX)
model = model.to(DEVICE)

# Speed & memory
model.gradient_checkpointing_enable()
model.config.use_cache = False

# =========================================================
# LOAD TINYSTORIES (FAST)
# =========================================================
print("🔹 Loading TinyStories dataset...")
dataset = load_dataset("roneneldan/TinyStories", split="train")

print(f"✅ Raw samples: {len(dataset)}")


def to_chat_format(example):
    return {
        "messages": [
            {
                "role": "system",
                "content": "You write short, simple stories."
            },
            {
                "role": "user",
                "content": "Write a short story."
            },
            {
                "role": "assistant",
                "content": example["text"]
            }
        ]
    }


dataset = dataset.map(to_chat_format, remove_columns=dataset.column_names)

# SMALL DATASET = FAST
dataset = dataset.shuffle(seed=42).select(range(1000))

print(f"✅ Final training samples: {len(dataset)}")

# =========================================================
# LoRA CONFIG
# =========================================================
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# =========================================================
# TRAINING ARGS
# =========================================================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    logging_steps=10,
    save_steps=200,
    save_total_limit=1,
    fp16=False,   # CPU safe
    optim="adamw_torch",
    report_to="none",
    remove_unused_columns=False
)

# =========================================================
# TRAINER
# =========================================================
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=lora_config,
    args=training_args
)

# =========================================================
# TRAIN
# =========================================================
print("🚀 FAST training started...")
trainer.train()

# =========================================================
# SAVE
# =========================================================
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("✅ FAST training completed!")
print(f"📁 Model saved at: {OUTPUT_DIR}")
