![Fake-news Classification](assets/banner.svg)

# Fake-News Classification

Comparison of a majority-class baseline, **TF-IDF with Multinomial Naive Bayes**, and an **embedding-based BiLSTM** for English news classification.

This release was **restored from implementation code printed in the author's archived implementation report dated 26 June 2025**. The original notebook was not recovered. The runnable Python entry point and evaluation safeguards were added during portfolio preparation. See [PROVENANCE.md](PROVENANCE.md).

## Models

| Model | Configuration inherited from the report |
| --- | --- |
| Majority class | Most-frequent-label DummyClassifier |
| Classical | 5,000 TF-IDF features; unigrams/bigrams; Multinomial Naive Bayes |
| Neural | Vocabulary 10,000; embedding 128; BiLSTM 64; dropout 0.5; dense 32 ReLU; sigmoid output |

Neural defaults retain Adam, binary cross-entropy, batch size 16, up to 20 epochs and early stopping on validation accuracy. Sequence length uses training-text length's 95th percentile, capped at 500.

The maintained release holds out 20% for testing, then 10% of the remainder for validation, with seed 42 and stratification. Both trained models receive identical training rows. Normalized duplicate articles and contradictory labels are removed before splitting. Tokenizer and TF-IDF vocabulary fit on training text only.

## Software demonstration

Use Python 3.12 in a virtual environment:

```bash
python -m pip install -r requirements.txt
python fake_news.py --data-dir data/demo --demo --basic-cleaning --models classical
```

Bundled articles are **synthetic software fixtures**. Their metrics are not benchmark results.

For a neural CPU smoke test:

```bash
python -m pip install -r requirements-neural.txt
python fake_news.py --data-dir data/demo --demo --basic-cleaning --models all --epochs 1 --max-length 32
```

Verified with TensorFlow 2.20.0, scikit-learn 1.8.0 and pandas 2.2.3. All three models executed and the BiLSTM completed one epoch. The integrity test also passed:

```bash
python -m unittest discover -s tests -v
```

## Dataset run

Obtain `True.csv` and `Fake.csv` from the [Fake and Real News Dataset by Clément Bisaillon](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset). Put them in `data/raw/`. Each requires `title` and `text` columns. Raw articles are not redistributed.

The report's preprocessing additionally uses English stopwords and WordNet lemmatization:

```bash
python -m nltk.downloader stopwords wordnet omw-1.4
python fake_news.py --data-dir data/raw --models all --output-dir outputs/full-run
```

Resource download needs network access. The verified `--basic-cleaning` demonstration skips those resource-dependent steps. Full-dataset training and the NLTK-resource path were not reproduced in the preparation environment.

Each run writes `metrics.json` with per-class, macro and weighted metrics, confusion matrices, input hashes and split/preprocessing details. `split_manifest.json` stores article hashes by partition.

## Limitations

- **The historical report's scores have not been reproduced here.**
- Dataset classification does not establish real-world fact-checking ability. Source/style cues may affect random-split results.
- Normalized deduplication does not eliminate near duplicates or source effects.
- Cross-source/temporal holdouts and repeated-seed evaluations remain future work.
- This coursework comparison is not a moderation or factual-verification service.
