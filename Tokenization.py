import itertools
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.normalizers import NFKC, Sequence, Lowercase


tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.normalizer = Sequence([NFKC(), Lowercase()])
tokenizer.pre_tokenizer = Whitespace()

trainer = BpeTrainer(
    vocab_size=52000,
    special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]
)
def get_training_corpus_iterator(
    en_dataset_path, te_dataset_path, sd_dataset_path,
    en_tokens_target, te_tokens_target, sd_tokens_target,
    batch_size=1000, text_column="text"
):

    language_ratio = ["en"] * 5 + ["te"] * 4 + ["sd"]

    en_dataset = load_dataset("text", data_files=en_dataset_path, split="train", streaming=True)
    te_dataset = load_dataset("text", data_files=te_dataset_path, split="train", streaming=True)
    sd_dataset = load_dataset("text", data_files=sd_dataset_path, split="train", streaming=True)

    datasets_iter = {
        "en": iter(en_dataset),
        "te": iter(te_dataset),
        "sd": iter(sd_dataset)
    }
    processed_chars = {"en": 0, "te": 0, "sd": 0}
    
    char_targets = {
        "en": en_tokens_target * 4,
        "te": te_tokens_target * 4,
        "sd": sd_tokens_target * 4
    }

    language_sampler = itertools.cycle(language_ratio)

    while True:
        if all(processed_chars[lang] >= char_targets[lang] for lang in ["en", "te", "sd"]):
            print("All token targets reached. Stopping.")
            break

        batch = []
        for _ in range(batch_size):
            lang = next(language_sampler)

            if processed_chars[lang] >= char_targets[lang]:
                for next_lang in language_sampler:
                    if processed_chars[next_lang] < char_targets[next_lang]:
                        lang = next_lang
                        break
                else:
                    break

            text = next(datasets_iter[lang])[text_column]
            batch.append(text)
            processed_chars[lang] += len(text)

        if not batch:
            break
            
        yield batch

paths = {
    "en_dataset_path": "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\english_corpus_merged.txt",
    "te_dataset_path": "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\telugu_corpus_merged.txt",
    "sd_dataset_path": "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\sindhi_segmented.txt",
}
targets = {
    "en_tokens_target": 1_500_000_000,
    "te_tokens_target": 1_200_000_000,
    "sd_tokens_target": 300_000_000,
}

training_iterator = get_training_corpus_iterator(**paths, **targets)


tokenizer.train_from_iterator(training_iterator, trainer=trainer)
tokenizer.save("my-multilingual-tokenizer.json")

print("Tokenizer training complete and saved!")

# You can now load it and use it
loaded_tokenizer = Tokenizer.from_file("my-multilingual-tokenizer.json")
encoding = loaded_tokenizer.encode("John is in the kitchen in English and ఇది తెలుగులో ఉంది.")

print("Encoded tokens:", encoding.tokens)
print("Encoded IDs:", encoding.ids)
