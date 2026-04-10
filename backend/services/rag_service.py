"""
rag_service.py — Retrieval-Augmented Generation Service
=======================================================
Retrieves similar SAS examples from database to give context to the LLM.

Supports two prompt strategies:
  - "full": Full examples with full code (for 7B+ models)
  - "full2ex": 2 truncated examples (~406 tokens, for 1.5B models)

Uses hybrid RAG: vector search (semantic) + full-text search (keyword).
"""

import re
import logging
from typing import List, Dict

import psycopg2
from sentence_transformers import SentenceTransformer

from backend.config import settings

logger = logging.getLogger(__name__)


def normalize_sas_code(sas_code: str) -> str:
    """
    Normalize SAS code by removing remote execution wrappers.
    Ensures queries use same embedding space as database.
    """
    code = re.sub(r'^\s*rsubmit\s*;?\s*$', '', sas_code, flags=re.IGNORECASE | re.MULTILINE)
    code = re.sub(r'^\s*endrsubmit\s*;?\s*$', '', code, flags=re.IGNORECASE | re.MULTILINE)
    lines = [line for line in code.split('\n') if line.strip()]
    return '\n'.join(lines).strip()


class RAGService:
    """Hybrid RAG service combining vector search and full-text search."""

    def __init__(self, model_name: str = None):
        if model_name is None:
            model_name = settings.EMBEDDINGS_MODEL
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        logger.info("Embedding model loaded successfully")

    def generate_embedding(self, text: str) -> List[float]:
        """Generate 768-dimensional embedding for text."""
        embedding = self.model.encode(text)
        return embedding.tolist()

    def search_similar_examples(
        self,
        sas_code: str,
        top_k: int = 3,
        similarity_threshold: float = 0.55,
    ) -> List[Dict]:
        """
        Hybrid RAG: combines vector search (semantic) + full-text search (keyword).
        Deduplicates and re-ranks results for best retrieval quality.
        """
        logger.info(f"Searching for {top_k} similar examples (hybrid RAG)...")

        normalized_code = normalize_sas_code(sas_code)
        query_embedding = self.generate_embedding(normalized_code)

        conn = psycopg2.connect(**settings.db_config)
        cursor = conn.cursor()

        # Vector search (semantic similarity)
        cursor.execute("""
            SELECT id, sas_code, python_code, sas_category,
                   1 - (embedding <=> %s::vector) as similarity,
                   'vector' as source
            FROM code_translations
            WHERE 1 - (embedding <=> %s::vector) > %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """, (query_embedding, query_embedding, similarity_threshold,
              query_embedding, top_k))
        vector_results = cursor.fetchall()

        # Full-text search (keyword matching)
        cursor.execute("""
            SELECT id, sas_code, python_code, sas_category,
                   ts_rank(sas_code_tsv, plainto_tsquery('english', %s)) as rank,
                   'fulltext' as source
            FROM code_translations
            WHERE sas_code_tsv @@ plainto_tsquery('english', %s)
            ORDER BY rank DESC
            LIMIT %s
        """, (normalized_code, normalized_code, top_k))
        fulltext_results = cursor.fetchall()

        cursor.close()
        conn.close()

        # Merge and deduplicate (vector results first as primary signal)
        seen_ids = set()
        merged = []

        for row in vector_results:
            if row[0] not in seen_ids:
                seen_ids.add(row[0])
                merged.append({
                    'id': row[0], 'sas_code': row[1], 'python_code': row[2],
                    'sas_category': row[3], 'similarity': round(row[4], 4),
                    'source': 'vector',
                })

        for row in fulltext_results:
            if row[0] not in seen_ids:
                seen_ids.add(row[0])
                merged.append({
                    'id': row[0], 'sas_code': row[1], 'python_code': row[2],
                    'sas_category': row[3], 'similarity': round(row[4], 4),
                    'source': 'fulltext',
                })

        examples = merged[:top_k]

        logger.info(
            f"Found {len(examples)} examples "
            f"(vector: {len(vector_results)}, fulltext: {len(fulltext_results)})"
        )
        return examples

    def build_prompt(self, user_sas_code: str, examples: List[Dict]) -> str:
        """
        Build full prompt with complete examples for larger models (7B+).
        Uses all retrieved examples with full SAS and Python code.
        """
        prompt = "You are a SAS to Python code translator. "
        prompt += "Translate the following SAS code to Python.\n\n"

        if examples:
            prompt += "Here are some similar examples for reference:\n\n"
            for i, ex in enumerate(examples, 1):
                prompt += f"Example {i} (similarity: {ex['similarity']}):\n"
                prompt += f"SAS:\n{ex['sas_code']}\n\n"
                prompt += f"Python:\n{ex['python_code']}\n\n"
                prompt += "-" * 80 + "\n\n"

        prompt += "Now translate ONLY this SAS code to Python. Do not use any logic from the examples above:\n\n"
        prompt += "All comments must start with #. Do not write plain text explanations outside of comments.\n\n"
        prompt += f"SAS:\n{user_sas_code}\n\n"
        prompt += "Python:\n"

        return prompt

    def build_full2ex_prompt(
        self,
        user_sas_code: str,
        examples: List[Dict],
        sas_max_chars: int = 500,
        python_max_chars: int = 400,
    ) -> str:
        """
        Build Full2ex prompt — optimized for small models (1.5B).

        Proven best strategy from experiments:
        - 2 full examples with truncated code
        - ~406 prompt tokens total
        - Results: 9/20 code logic wins, 0 catastrophic hallucinations
        - CodeBLEU 0.3730 (+8.7%), Functional 0.7683 (+23.1%)
        """
        prompt_parts = [
            "# Task: Translate ONLY the SAS code below to Python using pandas.",
            "# Do NOT copy or reuse logic from the reference examples.",
            "# Use reference examples only to understand the coding style.",
            "# Maintain exact variable names and business logic from the input SAS code.",
            "# All comments must start with #. Do not write plain text explanations outside of comments.",
            "# Reference examples:",
            "",
        ]

        for i, ex in enumerate(examples[:2], 1):
            sas_truncated = ex["sas_code"][:sas_max_chars]
            python_truncated = ex["python_code"][:python_max_chars]
            prompt_parts.extend([
                f"# Example {i}:",
                "# SAS:",
                sas_truncated,
                "# Python:",
                python_truncated,
                "",
            ])

        prompt_parts.extend([
            "# Translate:",
            "# SAS Code:",
            user_sas_code,
            "",
            "# Python Code:",
        ])

        return "\n".join(prompt_parts)
