from tokenizers import Tokenizer
from datasets import load_dataset
import os

def count_tokens_in_file(tokenizer_path, data_file_path, text_column="text"):

    if not os.path.exists(tokenizer_path):
        print(f"Error: Tokenizer file not found at '{tokenizer_path}'")
        return 0
    if not os.path.exists(data_file_path):
        print(f"Error: Data file not found at '{data_file_path}'")
        return 0

    print(f"Loading tokenizer from '{tokenizer_path}'...")
    tokenizer = Tokenizer.from_file(tokenizer_path)

    print(f"Streaming data from '{data_file_path}'...")

    dataset = load_dataset("text", data_files=data_file_path, split="train", streaming=True)

    total_tokens = 0
    processed_lines = 0
    for example in dataset:
        encoding = tokenizer.encode(example[text_column])
        total_tokens += len(encoding.ids)
        processed_lines += 1
        
        if processed_lines % 500_000 == 0:
            print(f"  ...processed {processed_lines:,} lines, current token count: {total_tokens:,}")
            
    print(f"Finished processing. Total lines: {processed_lines:,}\n")
    return total_tokens

TOKENIZER_FILE = "my-multilingual-tokenizer.json"

english_data_file = "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\english_corpus_merged.txt"
telugu_data_file = "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\telugu_corpus_merged.txt"
sindhi_data_file = "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\sindhi_segmented.txt"

print("--- Starting Token Count for English ---")
en_token_count = count_tokens_in_file(TOKENIZER_FILE, english_data_file)
print(f"✅ Total English Tokens: {en_token_count:,}\n")

print("--- Starting Token Count for Telugu ---")
te_token_count = count_tokens_in_file(TOKENIZER_FILE, telugu_data_file)
print(f"✅ Total Telugu Tokens: {te_token_count:,}\n")

print("--- Starting Token Count for Sindhi ---")
sd_token_count = count_tokens_in_file(TOKENIZER_FILE, sindhi_data_file)
print(f"✅ Total Sindhi Tokens: {sd_token_count:,}\n")