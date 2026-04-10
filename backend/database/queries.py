"""
queries.py — Layer 3: Persistence → Query Layer
================================================
All SQL queries isolated from business logic.
Matches existing database schema exactly.

Tables:
    - code_translations: RAG examples with vector embeddings
    - audit_logs: Translation history for compliance
    - feedback: User ratings (thumbs up/down)
"""

import logging
from typing import Optional, List, Dict
from backend.database.connection import get_connection, release_connection

logger = logging.getLogger(__name__)


class QueryLayer:
    """Encapsulates all database queries for the SAS2Py application."""

    # =========================================================================
    # RAG Queries — code_translations table
    # =========================================================================

    @staticmethod
    def search_similar_translations(
        embedding: List[float],
        top_k: int = 3,
        similarity_threshold: float = 0.5,
        category_filter: Optional[str] = None,
    ) -> List[Dict]:
        """
        Vector similarity search using pgvector cosine distance.
        Returns top-K most similar SAS→Python translation examples.

        Args:
            embedding: 768-dim vector of the input SAS code
            top_k: Number of results to return
            similarity_threshold: Minimum cosine similarity (0-1)
            category_filter: Optional SAS category to filter by

        Returns:
            List of dicts with keys: id, sas_code, python_code, sas_category, similarity
        """
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                embedding_str = "[" + ",".join(str(x) for x in embedding) + "]"

                if category_filter:
                    cur.execute("""
                        SELECT id, sas_code, python_code, sas_category, complexity,
                               1 - (embedding <=> %s::vector) AS similarity
                        FROM code_translations
                        WHERE sas_category = %s
                          AND 1 - (embedding <=> %s::vector) >= %s
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s;
                    """, (embedding_str, category_filter, embedding_str,
                          similarity_threshold, embedding_str, top_k))
                else:
                    cur.execute("""
                        SELECT id, sas_code, python_code, sas_category, complexity,
                               1 - (embedding <=> %s::vector) AS similarity
                        FROM code_translations
                        WHERE 1 - (embedding <=> %s::vector) >= %s
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s;
                    """, (embedding_str, embedding_str, similarity_threshold,
                          embedding_str, top_k))

                columns = [desc[0] for desc in cur.description]
                rows = cur.fetchall()
                results = [dict(zip(columns, row)) for row in rows]

            logger.info(f"RAG search: {len(results)} results (top_k={top_k}, threshold={similarity_threshold})")
            return results

        except Exception as e:
            logger.error(f"RAG search error: {e}")
            return []
        finally:
            release_connection(conn)

    @staticmethod
    def get_translation_by_id(translation_id: int) -> Optional[Dict]:
        """Retrieve a specific translation example by ID."""
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, sas_code, python_code, sas_category, complexity
                    FROM code_translations WHERE id = %s;
                """, (translation_id,))
                row = cur.fetchone()
                if row:
                    columns = [desc[0] for desc in cur.description]
                    return dict(zip(columns, row))
            return None
        except Exception as e:
            logger.error(f"Get translation error: {e}")
            return None
        finally:
            release_connection(conn)

    @staticmethod
    def get_category_stats() -> List[Dict]:
        """Get count of examples per SAS category."""
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT sas_category, count(*) as count
                    FROM code_translations
                    GROUP BY sas_category
                    ORDER BY count DESC;
                """)
                return [{"category": r[0], "count": r[1]} for r in cur.fetchall()]
        except Exception as e:
            logger.error(f"Category stats error: {e}")
            return []
        finally:
            release_connection(conn)

    # =========================================================================
    # Audit Log Queries — audit_logs table
    # =========================================================================

    @staticmethod
    def log_translation(
        sas_code: str,
        python_code: Optional[str],
        success: bool,
        error_message: Optional[str],
        processing_time_ms: int,
        model_used: str,
        rag_examples_used: int,
    ) -> int:
        """
        Log a translation attempt for compliance & tracking.
        Returns the audit_log id.
        """
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO audit_logs
                        (sas_code, python_code, success, error_message,
                         processing_time_ms, model_used, rag_examples_used)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING id;
                """, (
                    sas_code, python_code, success, error_message,
                    processing_time_ms, model_used, rag_examples_used,
                ))
                audit_id = cur.fetchone()[0]
                conn.commit()
                logger.info(f"Logged translation: audit_id={audit_id}, success={success}")
                return audit_id
        except Exception as e:
            logger.error(f"Audit log error: {e}")
            conn.rollback()
            return -1
        finally:
            release_connection(conn)

    # =========================================================================
    # Feedback Queries — feedback table
    # =========================================================================

    @staticmethod
    def save_feedback(
        translation_id: int,
        helpful: bool,
        comment: Optional[str] = None,
    ) -> int:
        """
        Save user feedback (thumbs up/down) for a translation.
        Returns feedback id.
        """
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO feedback (translation_id, helpful, comment)
                    VALUES (%s, %s, %s)
                    RETURNING id;
                """, (translation_id, helpful, comment))
                feedback_id = cur.fetchone()[0]
                conn.commit()
                logger.info(f"Saved feedback: id={feedback_id}, helpful={helpful}")
                return feedback_id
        except Exception as e:
            logger.error(f"Feedback save error: {e}")
            conn.rollback()
            return -1
        finally:
            release_connection(conn)

    @staticmethod
    def get_feedback_stats() -> Dict:
        """Get aggregate feedback statistics."""
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        count(*) FILTER (WHERE helpful = true) as thumbs_up,
                        count(*) FILTER (WHERE helpful = false) as thumbs_down,
                        count(*) as total
                    FROM feedback;
                """)
                row = cur.fetchone()
                return {"thumbs_up": row[0], "thumbs_down": row[1], "total": row[2]}
        except Exception as e:
            logger.error(f"Feedback stats error: {e}")
            return {"thumbs_up": 0, "thumbs_down": 0, "total": 0}
        finally:
            release_connection(conn)


# =========================================================================
# Test
# =========================================================================
