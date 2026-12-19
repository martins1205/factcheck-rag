"""
Step 2: build sentence-level Wikipedia evidence corpus from FEVER wiki-pages.
Run:  python src/data/02_build_corpus.py
"""

from pathlib import Path
import json
import pandas as pd
import zipfile

zip_path = Path(
    r"C:\Users\dmade\Downloads\factceck-arg\data\raw\fever\wiki-pages.zip"
)

extract_path = Path(
    r"C:\Users\dmade\Downloads\factceck-arg\data\raw\fever\wiki-pages"
)

extract_path.mkdir(parents=True, exist_ok=True)

if not zip_path.exists():
    raise FileNotFoundError(f"ZIP not found: {zip_path}")

with zipfile.ZipFile(zip_path, "r") as z:
    print("Files in ZIP:", len(z.namelist()))
    z.extractall(extract_path)

print("\nExtraction completed.")

# Inspect extracted structure
for item in list(extract_path.iterdir())[:15]:
    print(item.name)


DATA_RAW = Path("data/raw/fever")
DATA_PROCESSED = Path("data/processed")
CORPUS_OUT = DATA_PROCESSED / "evidence_corpus.parquet"
EVAL_IN = DATA_PROCESSED / "fever_eval.parquet"


def find_wiki_dir() -> Path:
    """Locate the folder containing FEVER Wikipedia JSONL shards."""

    shards = sorted(DATA_RAW.rglob("wiki-*.jsonl"))

    if not shards:
        raise FileNotFoundError(
            f"No wiki-*.jsonl files found under {DATA_RAW}. "
            "Check that wiki-pages.zip has been extracted."
        )

    wiki_dir = shards[0].parent

    print(f"[WIKI] Found Wikipedia directory: {wiki_dir}")
    print(f"[WIKI] Found {len(shards)} Wikipedia shard files")

    return wiki_dir


def collect_needed_pages(eval_df: pd.DataFrame) -> set[str]:
    """All Wikipedia page titles referenced as gold evidence by eval claims."""
    needed = set()
    for ev_json in eval_df["evidence_json"]:
        if ev_json is None or (isinstance(ev_json, float) and pd.isna(ev_json)):
            continue
        ev = json.loads(ev_json) if isinstance(ev_json, str) else ev_json
        if ev is None:
            continue
        for ev_set in ev:
            for item in ev_set:
                if item and len(item) >= 3 and item[2] is not None:
                    needed.add(item[2])
    return needed


def build_corpus(wiki_dir: Path, needed_pages: set[str]) -> pd.DataFrame:
    """Build a sentence-level corpus from relevant FEVER Wikipedia pages."""

    shards = sorted(wiki_dir.glob("wiki-*.jsonl"))

    print(f"[CORPUS] Using Wikipedia directory: {wiki_dir}")
    print(f"[CORPUS] Found {len(shards)} shard files")

    if not shards:
        raise FileNotFoundError(
            f"No wiki-*.jsonl files found in {wiki_dir}"
        )

    rows = []
    kept_pages = 0

    for shard in shards:
        print(f"[CORPUS] Processing {shard.name}")

        with open(shard, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                page = json.loads(line)

                title = page["id"]

                if title not in needed_pages:
                    continue

                kept_pages += 1

                lines = page["lines"].split("\n")

                for sid, sent in enumerate(lines):

                    if not sent.strip():
                        continue

                    rows.append({
                        "page_title": title,
                        "sentence_id": sid,
                        "sentence_text": sent,
                        "chunk_text": " ".join(
                            lines[max(0, sid - 1): sid + 2]
                        )
                    })

    print(f"[CORPUS] Kept {kept_pages} pages")
    print(f"[CORPUS] Extracted {len(rows)} sentences")

    return pd.DataFrame(rows)


def main():
    print("[STEP] loading eval claims")
    eval_df = pd.read_parquet(EVAL_IN)
    print(f"  {len(eval_df)} eval claims")
    if "evidence_json" not in eval_df.columns:
        raise RuntimeError(
            "fever_eval.parquet has no 'evidence_json' column — "
            "rerun step 1 first (01_load_inspect.py)."
        )

    needed = collect_needed_pages(eval_df)
    print(f"[STEP] eval claims reference {len(needed)} unique Wikipedia pages")

    wiki_dir = find_wiki_dir()
    corpus = build_corpus(wiki_dir, needed)

    if corpus.empty:
        raise RuntimeError("Corpus is empty — check the evidence field shape")

    pages_per = corpus.groupby("page_title").size()
    print(f"[SANITY] distinct pages: {corpus['page_title'].nunique()}")
    print(f"[SANITY] sentences per page: median={int(pages_per.median())} "
          f"min={pages_per.min()} max={pages_per.max()}")

    corpus.to_parquet(CORPUS_OUT, index=False)
    print(f"\n✅ saved {CORPUS_OUT}  ({len(corpus)} rows)")


if __name__ == "__main__":
    main()

    