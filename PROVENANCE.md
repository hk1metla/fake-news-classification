# Implementation provenance

Source: `NLP Mid Final.pdf`, 36 pages, cover date 26 June 2025.

SHA-256: `5c9d8cde6844ec0bd310b4140ac5f0ae26195a1faff8b8e326fe0f73b6c37f11`

The original notebook was not recovered in the inspected locations. This repository does not preserve its execution history or saved weights.

| Report pages | Source evidence |
| --- | --- |
| 17-19 | Text cleaning, English stopwords and WordNet lemmatization |
| 20-21 | Stratification, seed 42 and majority-class baseline |
| 24-25 | 5,000 TF-IDF features, (1,2) n-grams and Multinomial Naive Bayes |
| 27-29 | Training-only tokenizer, sequence cap 500, embedding 128, BiLSTM 64, dense 32, dropout, Adam and early stopping |

## AI-assisted restoration, November 2026

Printed code was organized into a command-line program. Additions include file loading, validation, normalized deduplication, contradictory-label removal, input hashes, split manifests, synthetic fixtures and an integrity test. A current Keras Input declaration replaces the historical Embedding input_length argument.

The release gives both trained models the same train/validation/test rows. The historical notebook trained its classical model on the full development partition and reserved validation internally for the neural model. These changes mean this is not an exact numerical replication.

The optional basic-cleaning demonstration omits resource-dependent NLTK steps and is identified in the metrics. Historical scores were not copied into new run output.

This is a transparent portfolio restoration of the author's coursework method, not an unchanged historical submission or a newly validated research result.
