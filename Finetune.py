import os, torch, json
from datasets import Dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer,
    set_seed,
)

# USER SETTINGS
#Ran on a Server in IIITH. Change BASE_CHECKPOINT to your desired base model path.
BASE_CHECKPOINT = r""
OUTPUT_DIR = "./qwen3_finetuned"

ENGLISH_JSON = "./QA_finetune_english.json"
TELUGU_JSON  = "./QA_finetune_telugu.json"

BLOCK_SIZE = 512
BATCH_SIZE = 2
GRAD_ACCUM = 8
LEARNING_RATE = 5e-5
EPOCHS = 3
SEED = 42
set_seed(SEED)

# DEVICE
USE_GPU = torch.cuda.is_available()
PIN_MEMORY = True if USE_GPU else False
NUM_WORKERS = 2 if USE_GPU else 0

# TOKENIZER & MODEL
print(f"Loading base checkpoint from {BASE_CHECKPOINT}...")
tokenizer = AutoTokenizer.from_pretrained(BASE_CHECKPOINT)
model = AutoModelForCausalLM.from_pretrained(BASE_CHECKPOINT)
tokenizer.model_max_length = BLOCK_SIZE

# JSON LOADER (auto-detect format)
def load_json_dataset(path):
    with open(path, "r", encoding="utf-8") as f:
        js = json.load(f)

    texts = []

    # Case 1: SQuAD format (English)
    if "data" in js:
        for article in js["data"]:
            for para in article.get("paragraphs", []):
                for qa in para.get("qas", []):
                    q = qa.get("question", "")
                    for ans in qa.get("answers", []):
                        a = ans.get("text", "")
                        if q and a:
                            texts.append(q + " " + a)

    # Case 2: Examples format (Telugu)
    elif "examples" in js:
        for ex in js["examples"]:
            q = ex.get("question", "")
            for ans in ex.get("answers", []):
                a = ans.get("text", "")
                if q and a:
                    texts.append(q + " " + a)

    else:
        raise ValueError(f"Unsupported JSON format in {path}")

    print(f"Loaded {len(texts)} samples from {path}")
    return Dataset.from_dict({"text": texts})

# LOAD DATASETS
en_ds = load_json_dataset(ENGLISH_JSON)
te_ds = load_json_dataset(TELUGU_JSON)
dataset = concatenate_datasets([en_ds, te_ds]).shuffle(seed=SEED)


def tokenize_fn(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=BLOCK_SIZE
    )

tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

# DATA COLLATOR
collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# TRAINING ARGS

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,
    save_strategy="epoch",
    save_total_limit=1,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    num_train_epochs=EPOCHS,
    logging_dir="./logs",
    logging_steps=50,
    report_to="none"
)

# TRAINER
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized,
    tokenizer=tokenizer,
    data_collator=collator
)

# -------------------------------
# TRAIN
# -------------------------------
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("✅ Finetuning complete. Model saved to", OUTPUT_DIR)
