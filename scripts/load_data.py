"""
load_data.py — Load Dataset into PostgreSQL with Embeddings
============================================================
Loads training dataset, generates 768-dim embeddings using
all-mpnet-base-v2, auto-classifies SAS category and complexity,
and inserts everything into the code_translations table.

Supports hybrid RAG: embeddings for vector search, tsvector for full-text.

Usage:
    python scripts/load_data.py
    python scripts/load_data.py --dataset training/datasets/training.json
"""

import json
import re
import os
import sys
import time
import logging
import argparse
from pathlib import Path

import psycopg2
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# Load .env from project root
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME", "sas_translator"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", ""),
}

EMBEDDING_MODEL = os.getenv("EMBEDDINGS_MODEL", "all-mpnet-base-v2")
DEFAULT_DATASET = "training/datasets/training.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ── SAS Code Processing ───────────────────────────────────────

def normalize_sas_code(sas_code: str) -> str:
    """Normalize SAS code by removing infrastructure wrappers."""
    code = re.sub(r'^\s*r?submit\s*;?\s*$', '', sas_code,
                  flags=re.IGNORECASE | re.MULTILINE)
    code = re.sub(r'^\s*endr?submit\s*;?\s*$', '', code,
                  flags=re.IGNORECASE | re.MULTILINE)
    lines = [line for line in code.split('\n') if line.strip()]
    return '\n'.join(lines).strip()


SAS_CATEGORIES = {
    "proc sql": r'\bproc\s+sql\b',
    "proc sort": r'\bproc\s+sort\b',
    "proc freq": r'\bproc\s+freq\b',
    "proc means": r'\bproc\s+means\b',
    "proc export": r'\bproc\s+export\b',
    "proc import": r'\bproc\s+import\b',
    "proc print": r'\bproc\s+print\b',
    "proc format": r'\bproc\s+format\b',
    "proc transpose": r'\bproc\s+transpose\b',
    "data step": r'\bdata\s+\w+',
    "macro": r'%macro\b|%let\b|%if\b',
}


def detect_sas_category(sas_code: str) -> str:
    """Detect primary SAS construct used in the code."""
    code_lower = sas_code.lower()
    for category, pattern in SAS_CATEGORIES.items():
        if re.search(pattern, code_lower):
            return category
    return "other"


def estimate_complexity(sas_code: str) -> str:
    """Estimate code complexity: simple / medium / complex."""
    lines = [l for l in sas_code.strip().split('\n') if l.strip()]
    num_lines = len(lines)
    num_procs = len(re.findall(r'\bproc\s+\w+', sas_code, re.IGNORECASE))
    has_macro = bool(re.search(r'%macro\b|%let\b', sas_code, re.IGNORECASE))
    has_subquery = bool(re.search(
        r'\bselect\b.*\bfrom\b.*\bselect\b', sas_code, re.IGNORECASE | re.DOTALL
    ))

    score = 0
    if num_lines > 20: score += 2
    elif num_lines > 8: score += 1
    if num_procs > 1: score += 1
    if has_macro: score += 2
    if has_subquery: score += 1

    if score >= 3: return "complex"
    if score >= 1: return "medium"
    return "simple"


# ── Main Pipeline ──────────────────────────────────────────────

def load_dataset(filepath: Path) -> list:
    """Load JSON dataset and normalize SAS code."""
    logger.info(f"Loading dataset from: {filepath}")
    with open(filepath, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    logger.info(f"Raw examples loaded: {len(raw_data)}")

    data = []
    skipped = 0
    for item in raw_data:
        sas_code = item.get("input", "").strip()
        python_code = item.get("output", "").strip()
        if not sas_code or not python_code:
            skipped += 1
            continue

        sas_normalized = normalize_sas_code(sas_code)
        if not sas_normalized:
            skipped += 1
            continue

        data.append({
            "sas_code": sas_normalized,
            "python_code": python_code,
            "sas_category": detect_sas_category(sas_normalized),
            "complexity": estimate_complexity(sas_normalized),
        })

    logger.info(f"Valid examples: {len(data)} | Skipped: {skipped}")

    # Category distribution
    cats = {}
    for d in data:
        cats[d["sas_category"]] = cats.get(d["sas_category"], 0) + 1
    for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
        logger.info(f"  {cat:<20} {count:>4}")

    return data


def generate_embeddings(data: list):
    """Generate 768-dim embeddings for normalized SAS code."""
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    sas_codes = [item['sas_code'] for item in data]
    logger.info(f"Generating embeddings for {len(sas_codes)} examples...")
    start = time.time()
    embeddings = model.encode(
        sas_codes, show_progress_bar=True, batch_size=32,
        normalize_embeddings=True,
    )
    elapsed = time.time() - start
    logger.info(f"Done in {elapsed:.1f}s | Dimension: {embeddings[0].shape[0]}")
    return embeddings


def insert_to_database(data: list, embeddings):
    """Clear existing data and insert fresh records."""
    logger.info("Connecting to database...")
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    cur.execute("DELETE FROM code_translations;")
    cur.execute("ALTER SEQUENCE code_translations_id_seq RESTART WITH 1;")
    logger.info("Cleared existing data")

    inserted = 0
    for i, (item, embedding) in enumerate(zip(data, embeddings)):
        try:
            cur.execute("""
                INSERT INTO code_translations
                    (sas_code, python_code, embedding, sas_category, complexity)
                VALUES (%s, %s, %s, %s, %s)
            """, (
                item['sas_code'], item['python_code'],
                embedding.tolist(), item['sas_category'], item['complexity'],
            ))
            inserted += 1
            if (i + 1) % 50 == 0:
                logger.info(f"  Inserted {i + 1}/{len(data)}...")
        except Exception as e:
            logger.error(f"Error on example {i}: {e}")

    conn.commit()
    cur.close()
    conn.close()
    logger.info(f"Inserted: {inserted} records")
    return inserted


def verify_database():
    """Verify data and hybrid RAG readiness."""
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) FROM code_translations;")
    total = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM code_translations WHERE embedding IS NOT NULL;")
    with_emb = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM code_translations WHERE sas_code_tsv IS NOT NULL;")
    with_tsv = cur.fetchone()[0]

    cur.close()
    conn.close()

    logger.info(f"Total rows: {total} | Embeddings: {with_emb} | Full-text: {with_tsv}")

    if total == with_emb and total > 0:
        logger.info(f"SUCCESS — {total} examples loaded. RAG database ready.")
    else:
        logger.warning("Some data missing — check counts above")

    return total


def main():
    parser = argparse.ArgumentParser(description="Load SAS2Py training data")
    parser.add_argument(
        "--dataset", default=DEFAULT_DATASET,
        help=f"Path to dataset JSON (default: {DEFAULT_DATASET})",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        logger.error(f"Dataset not found: {dataset_path}")
        sys.exit(1)

    data = load_dataset(dataset_path)
    embeddings = generate_embeddings(data)
    insert_to_database(data, embeddings)
    verify_database()


if __name__ == "__main__":
    main()
