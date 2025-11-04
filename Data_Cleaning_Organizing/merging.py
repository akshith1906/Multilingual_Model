from pathlib import Path
import shutil

def merge_text_files(input_dir: str, output_file: str):

    print("🚀 Starting file merge process...")

    input_path = Path(input_dir)
    output_path = Path(output_file)


    source_files = sorted(list(input_path.glob("*.txt")))

    if not source_files:
        print(f"⚠️ No .txt files found in '{input_path.resolve()}'.")
        print("Please check that the INPUT_DIR path is correct.")
        return

    print(f"✅ Found {len(source_files)} files to merge.")
    print(f"💾 Merged output will be saved to: {output_path.resolve()}")


    with open(output_path, 'wb') as f_out:
        for i, file_path in enumerate(source_files):
            print(f"   Merging '{file_path.name}'...")
            

            if i > 0:
                f_out.write(b"\n\n")

            with open(file_path, 'rb') as f_in:
                shutil.copyfileobj(f_in, f_out)

    print("\n🎉 Merging complete!")
    print(f"All files have been successfully merged into '{output_path.name}'.")


if __name__ == "__main__":
    # --- USER CONFIGURATION ---


    INPUT_DIR = "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\data\\telugu\\decompressed files"


    MERGED_FILE_PATH = "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\telugu_corpus_merged.txt"

    Path(MERGED_FILE_PATH).parent.mkdir(exist_ok=True, parents=True)

    merge_text_files(INPUT_DIR, MERGED_FILE_PATH)
