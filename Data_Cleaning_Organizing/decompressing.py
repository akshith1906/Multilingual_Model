import zstandard as zstd
from pathlib import Path
import shutil

def decompress_shards(input_dir: str, output_dir: str):

    print("Starting decompression...")

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    output_path.mkdir(exist_ok=True, parents=True)
    print(f"Output will be saved to: {output_path.resolve()}")

    compressed_files = list(input_path.glob("*.zst"))

    if not compressed_files:
        print(f"⚠️ No .zst files found in '{input_path.resolve()}'. Please check the INPUT_DIR path.")
        return

    for compressed_file_path in compressed_files:
       
        output_file_path = output_path / compressed_file_path.stem
        
        print(f"Decompressing '{compressed_file_path.name}' -> '{output_file_path.name}'...")

        with open(compressed_file_path, 'rb') as f_in:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(f_in) as reader:
                with open(output_file_path, 'wb') as f_out:
                    shutil.copyfileobj(reader, f_out)

    print("\n✅ Decompression complete!")


if __name__ == "__main__":
    
    INPUT_DIR = "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\data_english\\english\\refinedweb"
    OUTPUT_DIR = "C:\\Users\\mavur_crvzl5q\\Desktop\\College\\Semester 7\\LMAA\\mini_project\\data_english\\english\\refinedweb_txt"

    decompress_shards(INPUT_DIR, OUTPUT_DIR)