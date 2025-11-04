import zstandard as zstd
from datasets import load_dataset
from typing import Iterator, Dict, Optional
import os
import time
from pathlib import Path
import json

CONFIG = {
    "target_words": 2_000_000_000,
    "filters": {
        "min_chars": 500,
        "min_words": 100,
    },
    "sharding": {
        "max_shard_size": 3 * 1024 * 1024 * 1024,
        "compression_level": 3
    }
}

DOCUMENT_SEPARATOR = "\n\n"

def stream_refinedweb() -> Iterator[Dict]:
    print("Loading tiiuae/falcon-refinedweb ...")
    dataset = load_dataset(
        "tiiuae/falcon-refinedweb",
        streaming=True,
        split="train"
    )
    for i, example in enumerate(dataset):
        yield {
            "text": example["content"],
            "doc_id": i
        }

def estimate_word_count(text: str) -> int:
    return len(text.split())

def quality_filter(doc: Dict) -> Optional[Dict]:
    text = doc["text"]
    if not text or len(text.strip()) < 50:
        return None

    char_count = len(text)
    word_count = estimate_word_count(text)

    if char_count < CONFIG["filters"]["min_chars"]:
        return None
    if word_count < CONFIG["filters"]["min_words"]:
        return None

    doc["word_count"] = word_count
    doc["char_count"] = char_count
    return doc

class RawTextWriter:
    def __init__(self, output_dir: str, file_prefix: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.file_prefix = file_prefix
        self.current_shard = 0
        self.current_size = 0
        self.current_file = None
        self.compress_stream = None
        self.stats = {
            "shards_written": 0,
            "docs_written": 0,
            "total_words": 0,
            "total_chars": 0,
            "total_size_compressed": 0,
        }
        self._write_format_note()

    def _write_format_note(self):
        note_path = self.output_dir / "FORMAT_INFO.txt"
        with open(note_path, "w", encoding="utf-8") as f:
            f.write("Falcon RefinedWeb Raw Text Format\n")
            f.write("=================================\n\n")
            f.write("Documents are stored as raw text with document separators.\n")
            f.write(f"Document separator: {repr(DOCUMENT_SEPARATOR)}\n\n")
            f.write("Source: tiiuae/falcon-refinedweb\n")

    def _open_new_shard(self):
        if self.current_file:
            self._close_current_shard()
        filename = f"{self.file_prefix}_{self.current_shard:04d}.txt.zst"
        filepath = self.output_dir / filename
        self.current_file = open(filepath, "wb")
        compressor = zstd.ZstdCompressor(level=CONFIG["sharding"]["compression_level"])
        self.compress_stream = compressor.stream_writer(self.current_file)

    def _close_current_shard(self):
        if self.compress_stream:
            self.compress_stream.flush()
            self.compress_stream.close()
            self.compress_stream = None
        if self.current_file and not self.current_file.closed:
            size = self.current_file.tell()
            self.current_file.close()
            self.stats["total_size_compressed"] += size
            self.stats["shards_written"] += 1
        self.current_file = None
        self.current_shard += 1
        self.current_size = 0

    def write_document(self, doc: Dict):
        if (not self.current_file or
                self.current_size >= CONFIG["sharding"]["max_shard_size"]):
            self._open_new_shard()

        text = doc["text"].strip()
        if self.current_size > 0:
            full_text = DOCUMENT_SEPARATOR + text
        else:
            full_text = text

        text_bytes = full_text.encode("utf-8")
        self.compress_stream.write(text_bytes)
        self.current_size += len(text_bytes)
        self.stats["docs_written"] += 1
        self.stats["total_words"] += doc["word_count"]
        self.stats["total_chars"] += doc["char_count"]

    def close(self):
        if self.current_file:
            self._close_current_shard()

def collect_corpus():
    output_path = "data_english/english/refinedweb"
    writer = RawTextWriter(output_path, "refinedweb_english")
    stats = {
        "processed": 0,
        "kept": 0,
        "filtered_out": 0,
        "words_collected": 0,
        "start_time": time.time(),
    }

    print("Starting Falcon RefinedWeb collection...")
    print(f"Target: {CONFIG['target_words']:,} words")
    print(f"Output: {output_path}/")

    try:
        for doc in stream_refinedweb():
            stats["processed"] += 1
            filtered_doc = quality_filter(doc)
            if not filtered_doc:
                stats["filtered_out"] += 1
                continue

            writer.write_document(filtered_doc)
            stats["kept"] += 1
            stats["words_collected"] += filtered_doc["word_count"]

            if stats["words_collected"] >= CONFIG["target_words"]:
                print(f"Target reached: {stats['words_collected']:,} words!")
                break
    finally:
        writer.close()
        elapsed = time.time() - stats["start_time"]
        metadata = {
            "format": "raw_text_with_separators",
            "document_separator": DOCUMENT_SEPARATOR,
            "source_dataset": "tiiuae/falcon-refinedweb",
            "language": "english",
            "split": "train",
            "config": CONFIG,
            "stats": {
                **stats,
                "elapsed_hours": round(elapsed / 3600, 2),
                "words_per_second": stats["words_collected"] / elapsed if elapsed > 0 else 0,
                "keep_rate": stats["kept"] / stats["processed"] if stats["processed"] > 0 else 0,
            },
            "writer_stats": writer.stats,
        }
        output_dir = Path(output_path)
        output_dir.mkdir(exist_ok=True, parents=True)
        with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print("\nCOLLECTION COMPLETED")
        print(f"Metadata report saved to {output_dir / 'metadata.json'}")

if __name__ == "__main__":
    collect_corpus()
