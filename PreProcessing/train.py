# train.py  — full-pass streaming run
import os, math
import torch
from datasets import load_dataset
from transformers import (
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer,
    set_seed,
)

# -------------------------------
# USER SETTINGS
# -------------------------------
TOKENIZER_FILE = "data1.json"
PRETRAINING_CORPUS_PATH = "data2.txt"

# Use a NEW output dir to avoid auto-resume warnings
OUTPUT_DIR = "./collection_fullpass"

# Corpus size (tokens) — your estimate
TOTAL_CORPUS_TOKENS = 3_000_000_000

# Model/data knobs
BLOCK_SIZE = 1024          # context length
BATCH_SIZE = 2             # keep small on CPU; on GPU use 32–64
GRAD_ACCUM = 8
SHUFFLE_BUFFER = 10_000    # RAM-only shuffling

# Schedules/checkpointing
LEARNING_RATE = 5e-5
WARMUP_RATIO = 0.03
LOG_STEPS = 500
SAVE_STEPS = 5000          # save infrequently to limit I/O
SAVE_TOTAL = 1             # keep only last checkpoint

SEED = 42
set_seed(SEED)

# -------------------------------
# DEVICE HINTS
# -------------------------------
USE_GPU = torch.cuda.is_available()
TRY_BF16 = False
if USE_GPU:
    try:
        TRY_BF16 = torch.cuda.is_bf16_supported()
    except Exception:
        TRY_BF16 = False

PIN_MEMORY = True if USE_GPU else False
NUM_WORKERS = 2 if USE_GPU else 0

# -------------------------------
# TOKENIZER
# -------------------------------
print(f"Loading tokenizer from {TOKENIZER_FILE}...")
tokenizer = PreTrainedTokenizerFast(tokenizer_file=TOKENIZER_FILE)

specials_to_add = {}
if tokenizer.eos_token is None: specials_to_add["eos_token"] = "</s>"
if tokenizer.bos_token is None: specials_to_add["bos_token"] = "<s>"
if tokenizer.pad_token is None: specials_to_add["pad_token"] = "[PAD]"
if specials_to_add:
    print(f"Adding special tokens: {list(specials_to_add.keys())}")
    tokenizer.add_special_tokens(specials_to_add)

tokenizer.model_max_length = BLOCK_SIZE
EOS_ID = tokenizer.eos_token_id

# -------------------------------
# MODEL
# -------------------------------
vocab_size = len(tokenizer)
config = Qwen3Config(
    vocab_size=vocab_size,
    pad_token_id=tokenizer.pad_token_id,
    hidden_size=768,
    intermediate_size=2048,
    num_hidden_layers=12,
    num_attention_heads=12,
    num_key_value_heads=12,      # <<< fix KV heads
    max_position_embeddings=BLOCK_SIZE,
    use_cache=False,
)
model = Qwen3ForCausalLM(config)
model.resize_token_embeddings(len(tokenizer))

# -------------------------------
# STREAMING + SHUFFLE + CHUNK
# -------------------------------
dataset = load_dataset(
    "text",
    data_files={"train": PRETRAINING_CORPUS_PATH},
    split="train",
    streaming=True,
)

dataset = dataset.shuffle(buffer_size=SHUFFLE_BUFFER, seed=SEED)  # RAM-only shuffle

def tokenize_and_chunk(batch):
    texts = batch["text"]
    safe_texts = [(t if (t and t.strip()) else tokenizer.eos_token) for t in texts]

    enc = tokenizer(
        safe_texts,
        add_special_tokens=False,   # we insert EOS between docs
        truncation=False,           # we will window manually
        return_attention_mask=False,
    )

    # flatten docs with EOS boundaries
    all_ids = []
    for ids in enc["input_ids"]:
        all_ids.extend(ids)
        all_ids.append(EOS_ID)

    # fixed-size windows; hard clamp to BLOCK_SIZE to avoid length warnings
    chunks = [all_ids[i:i + BLOCK_SIZE] for i in range(0, len(all_ids), BLOCK_SIZE)]
    chunks = [c[:BLOCK_SIZE] for c in chunks]

    # drop tiny tail to reduce padding waste
    if chunks and len(chunks[-1]) < 16:
        chunks = chunks[:-1]

    if not chunks:
        return {"input_ids": [], "attention_mask": []}

    attention_masks = [[1] * len(c) for c in chunks]
    return {"input_ids": chunks, "attention_mask": attention_masks}

tokenized_dataset = dataset.map(
    tokenize_and_chunk,
    batched=True,
    batch_size=1000,
    remove_columns=["text"],   # drop raw strings
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
    pad_to_multiple_of=8 if USE_GPU else None,
)

# -------------------------------
# MAX_STEPS for ONE FULL PASS
# -------------------------------
effective_batch = BATCH_SIZE * GRAD_ACCUM
tokens_per_step = effective_batch * BLOCK_SIZE
MAX_STEPS = math.ceil(TOTAL_CORPUS_TOKENS / tokens_per_step)

warmup_steps = max(1, int(WARMUP_RATIO * MAX_STEPS))

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    max_steps=MAX_STEPS,                 # <<< full-pass target
    warmup_steps=warmup_steps,
    logging_steps=LOG_STEPS,
    save_steps=SAVE_STEPS,
    save_total_limit=SAVE_TOTAL,
    report_to="none",
    fp16=(USE_GPU and not TRY_BF16),
    bf16=(USE_GPU and TRY_BF16),
    remove_unused_columns=False,
    dataloader_pin_memory=PIN_MEMORY,
    dataloader_num_workers=NUM_WORKERS,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

# -------------------------------
# MAIN
# -------------------------------
def main():
    print("--- Checking system ---")
    print(f"CPU cores: {os.cpu_count()}")
    if USE_GPU:
        print(f" GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"    Mixed precision: {'bf16' if TRY_BF16 else 'fp16'}")
    else:
        print("⚠️ No GPU detected (training will be very slow).")
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f" Model with ~{total_params:.2f}M params")
    print(f"Info: effective batch = {effective_batch}, tokens/step ≈ {tokens_per_step:,}")
    print(f"Info: target corpus tokens = {TOTAL_CORPUS_TOKENS:,}")
    print(f"Info: computed max_steps (≈1 pass) = {MAX_STEPS:,}")

    # Fresh run (no resume) since we’re using a new OUTPUT_DIR
    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(" Training complete. Final model and tokenizer saved.")

if __name__ == "__main__":
    main()
