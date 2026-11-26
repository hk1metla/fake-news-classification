# Fake-News Classification

Comparison of a majority-class baseline, **TF-IDF with Multinomial Naive Bayes**, and an **embedding-based BiLSTM** for English news classification.

This release was **restored from implementation code printed in the author's archived implementation report dated 26 June 2025**. The original notebook was not recovered. The runnable Python entry point and evaluation safeguards were added during portfolio preparation. See [PROVENANCE.md](PROVENANCE.md).

## What changes when publisher cues are removed?

We ran the classical models on the full ISOT CSV pair, with basic text cleaning, seed 42 and identical article IDs in each split. From 44,898 input rows, 39,094 normalized articles remained. The test set held 7,819 articles. Reuters appears in 21,378 of 21,417 original true-labelled article bodies and 308 of 23,481 fake-labelled bodies.

| Model and input | Test accuracy | Macro F1 |
| --- | ---: | ---: |
| Majority class | 54.21% | 0.352 |
| TF-IDF + Naive Bayes, original text | 94.16% | 0.941 |
| Same model, Reuters datelines and mentions removed | 93.64% | 0.936 |

Removing these cues cost 0.51 percentage points of accuracy. Other source, topic and style cues remain. This random split measures separation of the two collections. It does not test factual verification or performance on new publishers. The BiLSTM has only a synthetic smoke result in this release. [Baseline metrics](results/baseline.json) · [Ablation metrics](results/ablation.json)

Repeat the comparison using the same data directory:

```bash
python fake_news.py --data-dir /path/to/isot --basic-cleaning --output-dir outputs/baseline
python fake_news.py --data-dir /path/to/isot --basic-cleaning --strip-source-cues --output-dir outputs/ablation
```

The two JSON files include input hashes, split hashes, confusion matrices and the number of exact train/test text matches after transformation (zero in both runs).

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

Resource download needs network access. The verified `--basic-cleaning` demonstration skips those resource-dependent steps. The full-dataset results above use basic cleaning. Full-dataset BiLSTM training and the NLTK-resource path were not reproduced.

Each run writes `metrics.json` with per-class, macro and weighted metrics, confusion matrices, input hashes and split/preprocessing details. `split_manifest.json` stores article hashes by partition.

## Limitations

- **The historical report's scores have not been reproduced here.**
- Dataset classification does not establish real-world fact-checking ability. Source/style cues may affect random-split results.
- Normalized deduplication does not eliminate near duplicates or source effects.
- Cross-source/temporal holdouts and repeated-seed evaluations remain future work.
- The trained scores depend on this corpus and its label definitions.
