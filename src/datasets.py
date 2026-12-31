import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

from src.text_processing import review_key


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"
SST_FILES = {
    "train-00000-of-00001.parquet": "c7921283b75a42e685f50edecb96798607ea0fcbfd0739ee8975f22c12d55f09",
    "validation-00000-of-00001.parquet": "fb00fe008f6828f86ba2beda8415a4cf5da0c884f21c5f238c87131b5aa19529",
}


def clean_reviews(frame, normalize=True):
    frame = frame.copy()
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Every label must be 0 (negative) or 1 (positive).")
    frame["text"] = frame["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    frame = frame[frame["text"] != ""].copy()
    frame["key"] = (
        frame["text"].map(review_key) if normalize else frame["text"].str.casefold()
    )
    frame = frame[frame["key"] != ""].copy()
    consistent = frame.groupby("key")["label"].transform("nunique") == 1
    frame = frame[consistent].drop_duplicates("key").drop(columns="key")
    return frame.reset_index(drop=True)


def load_uci():
    frames = []
    files = {
        "amazon": "amazon_cells_labelled.txt",
        "imdb": "imdb_labelled.txt",
        "yelp": "yelp_labelled.txt",
    }
    for source, filename in files.items():
        path = RAW / filename
        if not path.exists():
            raise FileNotFoundError(f"Put {filename} into data/raw before training.")
        frame = pd.read_csv(
            path, sep="\t", header=None, names=["text", "label"],
            quoting=csv.QUOTE_NONE, keep_default_na=False, encoding="utf-8",
        )
        frame["source"] = source
        frames.append(frame)
    return clean_reviews(pd.concat(frames, ignore_index=True), normalize=False)


def download_sst():
    RAW.mkdir(parents=True, exist_ok=True)
    for filename, expected_hash in SST_FILES.items():
        path = RAW / filename
        if not path.exists():
            url = (
                "https://huggingface.co/datasets/stanfordnlp/sst2/resolve/"
                f"{REVISION}/data/{filename}"
            )
            print(f"Downloading {filename} (first run only)...", flush=True)
            try:
                with urlopen(url, timeout=60) as response:
                    payload = response.read()
            except Exception as error:
                raise RuntimeError(
                    "Dataset download failed. Keep internet available for the first training run "
                    f"and try again. Source: {url}"
                ) from error
            if hashlib.sha256(payload).hexdigest() != expected_hash:
                raise ValueError(f"Download checksum failed for {filename}.")
            temporary = path.with_suffix(".part")
            temporary.write_bytes(payload)
            temporary.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"{filename} was modified or damaged. Remove it and run again.")


def prepare_data():
    uci = load_uci()
    uci_train, test = train_test_split(
        uci, test_size=0.20, random_state=42, stratify=uci["label"],
    )
    download_sst()
    sst_train = pd.read_parquet(RAW / "train-00000-of-00001.parquet")
    validation = pd.read_parquet(RAW / "validation-00000-of-00001.parquet")
    sst_train = sst_train.rename(columns={"sentence": "text"})[["text", "label"]]
    validation = validation.rename(columns={"sentence": "text"})[["text", "label"]]
    sst_train["source"] = "sst2"
    validation["source"] = "sst2"
    validation = clean_reviews(validation)

    test_keys = set(test["text"].map(review_key))
    validation = validation[~validation["text"].map(review_key).isin(test_keys)]
    reserved = test_keys | set(validation["text"].map(review_key))
    training = clean_reviews(pd.concat([uci_train, sst_train], ignore_index=True))
    training = training[~training["text"].map(review_key).isin(reserved)]

    prepared = ROOT / "data" / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    for name, frame in [("train", training), ("validation", validation), ("test", test)]:
        frame.to_csv(prepared / f"{name}.csv", index=False)
        print(f"{name.capitalize()}: {len(frame):,} examples")
    manifest = {
        "uci_cleaned_rows": len(uci),
        "train_rows": len(training),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "validation_source": "SST-2 official validation split",
        "test_source": "UCI fixed 20% split, seed 42, stratified by label",
        "sst2_revision": REVISION,
        "sst2_checksums": SST_FILES,
    }
    (prepared / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    return training, validation, test, manifest


if __name__ == "__main__":
    prepare_data()
