# SMS Shield — template-disjoint spam classification benchmark

AI-assisted educational project intended for student review; a historical SMS dataset benchmark, not a production spam service or security guarantee. It illustrates template leakage, imbalanced classification, and the trade-off between precision and recall. No user-supplied SMS, customer records, real messages, or learned vocabulary/model is included in this package.

## Reproduce

Python 3.11+; install dependencies in a clean virtual environment.

```bash
python -m pip install -r requirements.txt
curl -fL 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip' -o sms.zip
python -m unittest -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark.py --archive sms.zip --out results-reproduction.json
python verify_results.py results-reproduction.json
```

The offline verifier checks the shipped frozen report against its pinned SHA256, then compares the fresh aggregate report’s exact schema, metadata and counts, with absolute tolerance 1e-9 for numeric metrics. Unknown fields, duplicate keys, non-finite/out-of-range metrics and changed reports fail without printing candidate content. Run `python verify_results.py` without an argument to check the frozen report alone, without data or model fitting. A match checks aggregate equivalence only: it does not prove an independent run or certify underlying data provenance.

In Windows PowerShell, set `$env:OPENBLAS_NUM_THREADS="1"` and `$env:OMP_NUM_THREADS="1"`, then run the same Python commands. The CLI refuses to overwrite an existing output file, protecting the shipped frozen `results.json`; choose a new name for each reproduction. The CLI checks the exact official archive SHA256 and prints only aggregate results. Delete the downloaded archive after use if unnecessary. Do not publish the dataset, examples, feature names, learned weights or individual predictions; the historical corpus may contain personal information. No untrusted serialized models are loaded.

## Method

See `protocol.md` (frozen before scoring). Conservative normalized exact keys and binary-character-trigram near-duplicate groups are merged by connected components. Split these groups rather than individual messages; fold 0 is final test, fold 1 validation, remaining folds train. Normalization is **for grouping only**; all TF-IDF feature fitting and classifiers use only the training text. Threshold 0.5 is fixed. No model selection or threshold tuning was performed on the test split. A fixed synthetic adjacent-character swap in one eligible word tests sensitivity to minor text corruption. It does not establish adversarial resistance.

Source contains 5,574 messages (4,827 ham, 747 spam), 5,096 distinct normalized strings and 4,965 components, with zero conflicting-label groups. Train/validation/test counts are 3,344 / 1,115 / 1,115; spam counts 449 / 149 / 149. The groups are disjoint across splits (2,979 / 994 / 992). Some related templates may still remain across splits; group IDs are not sender IDs, and source/time metadata are unavailable.

## Measured result (frozen, one fixed split; original CPU wall time 19.085s)

| Model | Validation macro-F1 | Test macro-F1 | Test spam recall | Test AP | Stress macro-F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline | .4642 | .4642 | .0000 | .1336 | .4642 |
| Word logistic | .9232 | .9255 | .7785 | .9558 | .9326 |
| Word + character logistic | .9462 | .9414 | .8188 | .9683 | .9391 |

The combined model improved clean test macro-F1 by **1.58 percentage points** and caught 122 of 149 spam messages versus 116 for word-only; false positives declined from 2 to 1 among 966 ham messages. Stress changed 1,004 test messages. Word-only stress macro-F1 improved slightly, while combined declined slightly and still had higher macro-F1. This is a mixed sensitivity test, not proof the combined model is more robust in all cases. One synthetic transformation, one grouped split, same historical corpus, and unknown sender and time provenance limit generalization. Do not retune using these held-out results; use a new independent evaluation for later model changes.

No live communications or personal accounts were inspected or modified. This benchmark processes the public historical corpus locally without retaining per-message outputs; no model was deployed. All metrics are in `results.json`. No raw SMS data or learned model is distributed in this repository.

## Development and verification

This repository was developed with substantial AI assistance for implementation, testing and documentation. The published results are a prior measured, fixed-split CPU experiment, not a fresh model claim. The contract-test suite checks grouping, splits, metrics, output protection and aggregate reproduction verification using synthetic data; passing it does not mean independent data or model validation. CI runs the tests with Python 3.12 and validates the shipped aggregate report without downloading the corpus.

## Attribution

Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5CC84. Official metadata and license: https://archive.ics.uci.edu/dataset/228/sms%2Bspam%2Bcollection (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). Third-party dataset license applies to its underlying material. Original repository code is released under the MIT License; see `LICENSE`. The source data is independently obtained from UCI and is not redistributed here.
