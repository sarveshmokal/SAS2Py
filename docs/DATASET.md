# Dataset Documentation

## Overview

The SAS2Py project uses three datasets for model training and evaluation. All datasets contain SAS→Python translation pairs in JSON format, derived from real-world Deutsche Bank analytics workflows.

## Dataset Versions

| Dataset | File | Examples | Purpose |
|---------|------|----------|---------|
| Training | `training/datasets/training.json` | 164 | Fine-tuning the LLM models |
| Test | `training/datasets/test.json` | 20 | Evaluating translation quality |
| Validation | `training/datasets/validation.json` | 31 | Hyperparameter tuning |

**Note:** During the final training phase, the training and validation datasets were merged to maximize available training data. This decision was made due to the limited dataset size (164 + 31 = 195 total examples).

## Data Format

Each example is a JSON object with three fields:

```json
{
    "instruction": "Translate the following SAS code into Python. Maintain the exact variable names, business logic, and mapping categories.",
    "input": "proc sort data=mydata; by name; run;",
    "output": "import pandas as pd\n\nmydata = mydata.sort_values(by='name').reset_index(drop=True)"
}
```

| Field | Description |
|-------|-------------|
| `instruction` | Standard prompt instruction (same for all examples) |
| `input` | Original SAS code to be translated |
| `output` | Reference Python translation |

## SAS Category Distribution

The training dataset covers the following SAS constructs:

| Category | Count | Description |
|----------|-------|-------------|
| macro | ~45 | SAS macro definitions (%macro, %mend, %let) |
| proc_sql | ~32 | PROC SQL queries with CREATE TABLE, JOINs, GROUP BY |
| data_step | ~28 | DATA step operations with SET, MERGE, IF-THEN |
| proc_sort | ~15 | Sorting operations |
| proc_export | ~10 | Exporting to Excel, CSV |
| proc_format | ~8 | Format definitions (PROC FORMAT, VALUE) |
| proc_stats | ~7 | PROC MEANS, PROC FREQ, PROC SUMMARY |
| macro_variable | ~6 | %let variable definitions |
| remote_submit | ~5 | RSUBMIT/ENDRSUBMIT blocks |
| other | ~8 | Miscellaneous constructs |

## Complexity Distribution

| Complexity | Criteria | Count |
|------------|----------|-------|
| Simple | < 300 chars, ≤ 1 nested construct | ~50 |
| Medium | < 1500 chars or ≤ 3 nested constructs | ~75 |
| Complex | ≥ 1500 chars or > 3 nested constructs | ~39 |

## Data Source

The SAS code samples were provided by Deutsche Bank AG as part of the university capstone partnership. The team members manually wrote equivalent Python translations, which were validated for correctness.

**Languages in the dataset:** The SAS code samples contain German variable names and comments (e.g., `Kundenbasis`, `Produkteinteilung`, `Wöchentliches Monitoring`), reflecting the original Deutsche Bank analytics environment.

## Data Processing

Before use in the RAG pipeline, SAS code is normalized:

1. **Remote execution wrappers removed:** `rsubmit;` and `endrsubmit;` are stripped since they are infrastructure-level commands with no Python equivalent.
2. **Blank lines collapsed:** Multiple blank lines are reduced to single blank lines.
3. **Embeddings generated:** Each normalized SAS code snippet is embedded using `all-mpnet-base-v2` (768 dimensions) for vector similarity search.
4. **Full-text index built:** PostgreSQL tsvector is auto-generated via a database trigger for keyword-based search.

## Pre-Built Database

A pre-built SQL dump (`database/code_translations.sql`) is included in the repository. This contains all 164 examples with pre-computed embeddings and tsvector indexes, ready to load:

```bash
psql -U your_username -d sas_translator -f database/code_translations.sql
```

Alternatively, generate fresh embeddings from the JSON files:

```bash
python scripts/load_data.py
```

## Adding New Examples

To expand the dataset:

1. Add new examples to `training/datasets/training.json` in the same format
2. Reload the database: `python scripts/load_data.py`
3. The script will clear existing data and re-insert with fresh embeddings
