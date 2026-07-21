# Product Attribute Extraction Pipeline

An AI/NLP pipeline that converts unstructured fashion product descriptions into
structured attributes: **category, silhouette, fabric, neckline, sleeve, length,
embellishment, color**.

## Structure

```
webvory_project/
├── data/
│   ├── generate_dataset.py           # synthetic dataset generator
│   └── product_attributes_dataset.csv  # 90 labeled descriptions
├── models/
│   ├── train.py                      # trains model + writes eval report
│   ├── product_attribute_model.pkl   # fitted sklearn pipeline
│   ├── label_encoders.pkl            # per-attribute LabelEncoders
│   ├── evaluation_report.json
│   └── evaluation_report.md
├── app/
│   └── main.py                       # FastAPI service (POST /extract)
├── tests/
│   └── test_extract.py
└── requirements.txt
```

## 1. Dataset

`data/generate_dataset.py` produces 90 unique, template-generated product
descriptions labeled across all 8 attributes (well above the 50-row minimum).
Each description is built from randomized combinations of attribute values
inserted into one of four sentence templates, so the surface phrasing varies
while the ground-truth labels stay exact — this gives a clean, reproducible
CSV to train against. Swap in real catalog descriptions here for production use.

## 2. Model

`models/train.py` builds one shared TF-IDF vectorizer (word + bigrams) feeding
a `MultiOutputClassifier(LogisticRegression)` — one classification head per
attribute, all trained in a single `sklearn` `Pipeline`. `class_weight="balanced"`
compensates for uneven label frequency in the small dataset.

Run it:
```bash
cd models && python3 train.py
```

## 3. API

`app/main.py` is a FastAPI service exposing:

```
POST /extract
Body:   {"description": "Women's red cotton round neck half sleeve kurti with embroidery"}
Return: {"category": "Kurti", "silhouette": "Straight", "fabric": "Cotton", ...}
```

Run it:
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Also exposes `GET /health` for a liveness check.

## 4. Evaluation

Full metrics are in `models/evaluation_report.md` / `.json` (regenerated each
training run). On an 80/20 split (72 train / 18 test):

| Attribute | Accuracy | Macro F1 |
|---|---|---|
| category | 0.667 | 0.676 |
| silhouette | 0.722 | 0.559 |
| fabric | 0.778 | 0.776 |
| neckline | 0.833 | 0.732 |
| sleeve | 1.000 | 1.000 |
| length | 0.611 | 0.608 |
| embellishment | 0.500 | 0.549 |
| color | 0.500 | 0.402 |

**Overall average accuracy: 0.701 · Overall average macro-F1: 0.663**

### Common failure cases
- **Color and embellishment** are the weakest attributes — these have the most
  possible values relative to dataset size, so the classifier sees too few
  examples per class (long-tail problem).
- **Sleeve** is a solved case here — only 5 possible values with clean,
  distinctive keywords ("sleeveless", "puff sleeve"), so it's a good sanity
  check that the pipeline works end-to-end.
- Misclassifications cluster on descriptions where two attribute values share
  vocabulary (e.g. "boat neck" vs "round neck" both contain "neck"; TF-IDF
  bigrams help but don't fully disambiguate on a small corpus).
- This dataset is template-generated, so real catalog copy — inconsistent
  phrasing, typos, marketing language, missing attributes — will be harder
  than these numbers suggest. Treat these as a floor for pipeline correctness,
  not a ceiling for production accuracy.

## Honest scope note

This was built end-to-end (dataset, training, API, tests, eval) to satisfy the
assignment's four requirements. The dataset is synthetic/template-based rather
than scraped from a real catalog — swapping in real labeled product copy is
the main lever for improving the accuracy numbers above.
