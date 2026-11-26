"""Portfolio restoration of the CM3060 implementation printed in the 2025 report.

See PROVENANCE.md for the original method and changes in this runnable release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import string
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def clean_text(text: str) -> str:
    """Cleaning operations transcribed from report page 18."""
    text = text.lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub("[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\n", "", text)
    text = re.sub(r"\w*\d\w*", "", text)
    return " ".join(text.split())


DATELINE = re.compile(r"^\s*[^()\n]{0,90}\(Reuters\)\s*[-:–]?\s*", re.IGNORECASE)
WIRE_NAME = re.compile(r"\bReuters\b", re.IGNORECASE)


def strip_source_cues(title, body):
    """Remove a leading Reuters dateline and remaining whole-word mentions in both fields."""
    return WIRE_NAME.sub(" ", title + " " + DATELINE.sub("", body, count=1))


def normalize_texts(texts, *, use_nltk):
    texts = texts.map(clean_text)
    if not use_nltk:
        return texts
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    try:
        words = set(stopwords.words("english"))
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("libraries")
    except LookupError as error:
        raise RuntimeError("Install NLTK resources with python -m nltk.downloader stopwords wordnet omw-1.4") from error
    return texts.map(lambda text: " ".join(lemmatizer.lemmatize(word) for word in text.split() if word not in words))


def prepare_data(data_dir: Path, *, use_nltk: bool = True) -> tuple[pd.DataFrame, dict]:
    frames = []
    audit = {"input_rows": 0, "empty_rows_removed": 0, "duplicates_removed": 0,
             "conflicting_rows_removed": 0}
    for filename, label in [("True.csv", 0), ("Fake.csv", 1)]:
        path = data_dir / filename
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not {"title", "text"}.issubset(frame.columns):
            raise ValueError(f"{filename} needs title and text columns.")
        audit["input_rows"] += len(frame)
        frame = frame[["title", "text"]].copy()
        frame["label"] = label
        frame["processed_text"] = normalize_texts(frame.title + " " + frame.text, use_nltk=use_nltk)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)

    empty = data.processed_text.eq("")
    audit["empty_rows_removed"] = int(empty.sum())
    data = data.loc[~empty].copy()
    # Discard contradictory labels before choosing one row per normalized article.
    label_counts = data.groupby("processed_text").label.nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    mask = data.processed_text.isin(conflicting)
    audit["conflicting_rows_removed"] = int(mask.sum())
    data = data.loc[~mask].copy()
    before = len(data)
    data = data.drop_duplicates("processed_text").reset_index(drop=True)
    audit["duplicates_removed"] = before - len(data)
    data["article_id"] = data.processed_text.map(lambda text: hashlib.sha256(text.encode()).hexdigest())
    audit["retained_rows"] = len(data)
    audit["class_counts"] = {str(k): int(v) for k, v in data.label.value_counts().items()}
    if len(audit["class_counts"]) != 2 or min(data.label.value_counts()) < 10:
        raise ValueError("At least 10 distinct, non-empty articles per class are required after cleaning.")
    return data, audit


def split_data(data: pd.DataFrame, seed: int):
    development, test = train_test_split(data, test_size=0.2, random_state=seed, stratify=data.label)
    train, validation = train_test_split(development, test_size=0.1, random_state=seed,
                                        stratify=development.label)
    groups = [set(part.article_id) for part in (train, validation, test)]
    if any(groups[a] & groups[b] for a, b in [(0, 1), (0, 2), (1, 2)]):
        raise AssertionError("Normalized article overlap across splits.")
    return train, validation, test


def evaluate(labels, predictions) -> dict:
    return {
        "classification_report": classification_report(
            labels, predictions, labels=[0, 1], target_names=["dataset_true", "dataset_fake"],
            output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "label_order": [0, 1],
    }


def train_classical(train, test) -> dict:
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train.processed_text, train.label)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("classifier", MultinomialNB()),
    ])
    model.fit(train.processed_text, train.label)
    return {"majority_class": evaluate(test.label, dummy.predict(test.processed_text)),
            "tfidf_multinomial_nb": evaluate(test.label, model.predict(test.processed_text))}


def train_neural(train, validation, test, *, seed, epochs, batch_size, max_length=None) -> dict:
    # Limit thread use for reproducible CPU smoke tests and modest machines.
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    tf.keras.utils.set_random_seed(seed)
    vocabulary_size = 10000
    length = max_length or min(500, max(1, int(train.processed_text.map(lambda text: len(text.split())).quantile(0.95))))
    tokenizer = Tokenizer(num_words=vocabulary_size, oov_token="<unk>")
    tokenizer.fit_on_texts(train.processed_text)

    def encode(frame):
        return pad_sequences(tokenizer.texts_to_sequences(frame.processed_text),
                             maxlen=length, padding="post", truncating="post")

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(length,), dtype="int32"),
        tf.keras.layers.Embedding(vocabulary_size, 128),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64)),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1

    def dataset(frame, *, shuffle=False):
        result = tf.data.Dataset.from_tensor_slices((encode(frame), frame.label.to_numpy(dtype=np.float32)))
        if shuffle:
            result = result.shuffle(len(frame), seed=seed)
        return result.batch(batch_size).with_options(options)

    history = model.fit(dataset(train, shuffle=True), validation_data=dataset(validation),
                        epochs=epochs, verbose=0, shuffle=False,
                        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5,
                                                                   restore_best_weights=True)])
    # Direct batch inference avoids creating another prediction thread pool.
    predictions = (model(encode(test), training=False).numpy().ravel() > 0.5).astype(int)
    metrics = evaluate(test.label, predictions)
    metrics.update({"epochs_completed": len(history.history["loss"]), "sequence_length": length,
                    "tensorflow_version": tf.__version__})
    return {"embedding_bilstm": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--models", choices=["classical", "neural", "all"], default="classical")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--basic-cleaning", action="store_true", help="Skip the report's NLTK stopwords and lemmatization.")
    parser.add_argument("--strip-source-cues", action="store_true", help="Remove Reuters datelines and mentions after fixing the article splits.")
    parser.add_argument("--demo", action="store_true", help="Label this run as a synthetic software smoke test.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or (args.max_length is not None and args.max_length < 1):
        parser.error("epochs, batch size and maximum length must be positive.")
    if args.data_dir.resolve() == (Path(__file__).parent / "data/demo").resolve() and not args.demo:
        parser.error("The bundled synthetic fixtures require --demo.")
    data, audit = prepare_data(args.data_dir, use_nltk=not args.basic_cleaning)
    train, validation, test = split_data(data, args.seed)
    if args.strip_source_cues:
        def transform(frame):
            raw = pd.Series([strip_source_cues(title, body) for title, body in zip(frame.title, frame.text)], index=frame.index)
            return frame.assign(processed_text=normalize_texts(raw, use_nltk=not args.basic_cleaning))
        train, validation, test = (transform(frame) for frame in (train, validation, test))
    result = {"source_cues_removed": args.strip_source_cues,
              "test_rows_with_exact_training_text": int(test.processed_text.isin(set(train.processed_text)).sum()),
              "split_sha256": {name: hashlib.sha256("\n".join(frame.article_id).encode()).hexdigest()
                               for name, frame in [("train", train), ("validation", validation), ("test", test)]},
              "run_type": "synthetic_smoke_test" if args.demo else "dataset_evaluation",
              "seed": args.seed, "preprocessing": "basic" if args.basic_cleaning else "report_nltk",
              "data_audit": audit, "split_rows": {"train": len(train), "validation": len(validation), "test": len(test)},
              "input_sha256": {name: hashlib.sha256((args.data_dir/name).read_bytes()).hexdigest()
                               for name in ["True.csv", "Fake.csv"]}, "models": {}}
    if args.models in {"classical", "all"}:
        result["models"].update(train_classical(train, test))
    if args.models in {"neural", "all"}:
        result["models"].update(train_neural(train, validation, test, seed=args.seed, epochs=args.epochs,
                                           batch_size=args.batch_size, max_length=args.max_length))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    (args.output_dir / "split_manifest.json").write_text(json.dumps(
        {name: frame.article_id.tolist() for name, frame in [("train", train), ("validation", validation), ("test", test)]}, indent=2))
    print(f"Saved {args.output_dir / 'metrics.json'} ({result['run_type']}).")


if __name__ == "__main__":
    main()
