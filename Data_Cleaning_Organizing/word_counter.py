import os

def count_words_in_file(data_file_path):

    if not os.path.exists(data_file_path):
        print(f"Error: Data file not found at '{data_file_path}'")
        return 0

    print(f"Streaming data from '{data_file_path}'...")
    
    total_words = 0
    processed_lines = 0

    with open(data_file_path, 'r', encoding='utf-8') as f:
        for line in f:

            total_words += len(line.split())
            processed_lines += 1
            
            if processed_lines % 1_000_000 == 0:
                print(f"  ...processed {processed_lines:,} lines, current word count: {total_words:,}")
            
    print(f"Finished processing. Total lines: {processed_lines:,}\n")
    return total_words

english_data_file = "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\english_corpus_merged.txt"
telugu_data_file = "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\telugu_corpus_merged.txt"
sindhi_data_file = "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\sindhi_segmented.txt"

print("--- Starting Word Count for English ---")
en_word_count = count_words_in_file(english_data_file)
print(f"✅ Total English Words: {en_word_count:,}\n")

print("--- Starting Word Count for Telugu ---")
te_word_count = count_words_in_file(telugu_data_file)
print(f"✅ Total Telugu Words: {te_word_count:,}\n")

print("--- Starting Word Count for Sindhi ---")
sd_word_count = count_words_in_file(sindhi_data_file)
print(f"✅ Total Sindhi Words: {sd_word_count:,}\n")