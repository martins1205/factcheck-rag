

from pathlib import Path
import json
import pandas as pd
import zipfile


# Project root directory
PROJECT_ROOT = Path(r"C:\Users\dmade\Downloads\factceck-arg")

# Raw data directory
DATA_RAW = PROJECT_ROOT / "data" / "raw"

# Processed data directory
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

# Create directories if they do not exist
DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

print("Project root:", PROJECT_ROOT)
print("Raw data:", DATA_RAW)
print("Processed data:", DATA_PROCESSED)
# ---------------------------------------------------------------------------
# 0. CONFIG — edit these paths to match what you downloaded
# ---------------------------------------------------------------------------
DATA_RAW = Path("data/raw")
DATA_PROCESSED = Path("data/processed")
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

# FEVER: point to one of the .jsonl files you downloaded
# Common names: train.jsonl, shared_task_dev.jsonl, paper_dev.jsonl
FEVER_FILES = {
    "train": DATA_RAW / "fever" / "train.jsonl",
    "paper_dev": DATA_RAW / "fever" / "shared_task_dev.jsonl",
}

print(FEVER_FILES)


for name, path in FEVER_FILES.items():
    print(f"{name}: {'FOUND' if path.exists() else 'NOT FOUND'}")
    print(path)
# If your files are named differently, change the right-hand side.


# ZIP file location
zip_path = Path(
    r"C:\Users\dmade\Downloads\factceck-arg\data\raw\liar_dataset.zip"
)

# Extraction destination
extract_path = Path(
    r"C:\Users\dmade\Downloads\factceck-arg\data\raw\liar"
)

# Create destination
extract_path.mkdir(parents=True, exist_ok=True)

# Extract files
with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(extract_path)

print("LIAR dataset extracted successfully!")

# Display extracted files
for file in extract_path.rglob("*"):
    if file.is_file():
        print(file)

# LIAR: the TSV files from the liar_dataset.zip
LIAR_FILES = {
    "train": DATA_RAW / "liar" / "train.tsv",
    "valid": DATA_RAW / "liar" / "valid.tsv",
    "test":  DATA_RAW / "liar" / "test.tsv",
}


N_PER_CLASS = 1000
SEED = 42

FEVER_LABEL_MAP = {
    "SUPPORTS": "SUPPORTED",
    "REFUTES": "REFUTED",
    "NOT ENOUGH INFO": "NEI",
}


def load_fever(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"FEVER file not found: {path}")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    print(f"[FEVER] {path.name}: {len(df)} claims, columns={list(df.columns)}")
    print(df["label"].value_counts().to_string())
    df["veracity"] = df["label"].map(FEVER_LABEL_MAP)
    df["claim"] = df["claim"].astype(str)
    df["dataset"] = "fever"
    df["evidence_json"] = df["evidence"].apply(
        lambda x: json.dumps(x) if x is not None else None
    )
    return df[["id", "claim", "label", "veracity", "evidence_json", "dataset"]]


LIAR_COLS = [
    "id", "label", "statement", "subject", "speaker", "job", "state", "party",
    "barely_true", "false", "half_true", "mostly_true", "pants_on_fire", "context",
]

LIAR_TO_FEVER = {
    "true": "SUPPORTED",
    "mostly-true": "SUPPORTED",
    "false": "REFUTED",
    "pants-fire": "REFUTED",
    "half-true": "NEI",
    "barely-true": "NEI",
}


def load_liar(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"LIAR file not found: {path}")
    df = pd.read_csv(path, sep="\t", header=None, names=LIAR_COLS)
    print(f"[LIAR] {path.name}: {len(df)} claims")
    print(df["label"].value_counts().to_string())
    df["veracity"] = df["label"].map(LIAR_TO_FEVER)
    df["claim"] = df["statement"].astype(str)
    df["dataset"] = "liar"
    return df[["id", "claim", "label", "veracity", "dataset"]]


def stratified_sample(df: pd.DataFrame, label_col: str,
                      n_per_class: int, seed: int) -> pd.DataFrame:
    return (df.groupby(label_col, group_keys=False)
              .apply(lambda g: g.sample(min(len(g), n_per_class), random_state=seed))
              .reset_index(drop=True))


def main():
    fever_train = load_fever(FEVER_FILES["train"])
    fever_dev   = load_fever(FEVER_FILES["paper_dev"])

    fever_eval = stratified_sample(fever_dev, "veracity", N_PER_CLASS, SEED)
    print(f"\n[FEVER] eval sample: {len(fever_eval)} claims")
    print(fever_eval["veracity"].value_counts().to_string())

    liar_train = load_liar(LIAR_FILES["train"])
    liar_test  = load_liar(LIAR_FILES["test"])

    liar_eval = stratified_sample(liar_test, "veracity", N_PER_CLASS, SEED)
    print(f"\n[LIAR] eval sample: {len(liar_eval)} claims")
    print(liar_eval["veracity"].value_counts().to_string())

    assert fever_train["veracity"].notna().all(),  "FEVER: unmapped labels"
    assert liar_train["veracity"].notna().all(),   "LIAR: unmapped labels"
    assert set(fever_eval["veracity"]) == {"SUPPORTED", "REFUTED", "NEI"}
    assert set(liar_eval["veracity"]).issubset({"SUPPORTED", "REFUTED", "NEI"})

    fever_train.to_parquet(DATA_PROCESSED / "fever_train.parquet")
    fever_eval.to_parquet(DATA_PROCESSED / "fever_eval.parquet")
    liar_train.to_parquet(DATA_PROCESSED / "liar_train.parquet")
    liar_eval.to_parquet(DATA_PROCESSED / "liar_eval.parquet")

    print("\n✅ Saved to data/processed/:")
    for f in sorted(DATA_PROCESSED.glob("*.parquet")):
        print("  -", f.name)


if __name__ == "__main__":
    main()