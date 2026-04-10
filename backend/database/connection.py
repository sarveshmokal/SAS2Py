"""
connection.py — Database Connection Management
===============================================
PostgreSQL connection pool with pgvector support.
Uses centralized config from backend.config.
"""

import logging

import psycopg2
from psycopg2 import pool

from backend.config import settings

logger = logging.getLogger(__name__)

connection_pool = None


def initialize_pool(min_conn=2, max_conn=None):
    """Initialize PostgreSQL connection pool."""
    global connection_pool
    if max_conn is None:
        max_conn = settings.DB_POOL_SIZE

    try:
        connection_pool = psycopg2.pool.SimpleConnectionPool(
            min_conn, max_conn, **settings.db_config
        )
        if connection_pool:
            logger.info(f"Connection pool created ({min_conn}-{max_conn} connections)")
            return connection_pool
    except Exception as e:
        logger.error(f"Error creating connection pool: {e}")
        raise


def get_connection():
    """Get a connection from the pool."""
    if connection_pool is None:
        initialize_pool()

    try:
        return connection_pool.getconn()
    except Exception as e:
        logger.error(f"Error getting connection: {e}")
        raise


def release_connection(connection):
    """Return connection to the pool."""
    if connection_pool:
        connection_pool.putconn(connection)


def close_pool():
    """Close all connections in the pool."""
    global connection_pool
    if connection_pool:
        connection_pool.closeall()
        logger.info("Connection pool closed")
        connection_pool = None


def test_connection():
    """Test database connectivity. Returns True on success."""
    try:
        conn = psycopg2.connect(**settings.db_config)
        cursor = conn.cursor()
        cursor.execute("SELECT version();")
        version = cursor.fetchone()[0]
        cursor.close()
        conn.close()
        logger.info(f"Database connection successful: {version[:50]}...")
        return True
    except Exception as e:
        logger.error(f"Database connection failed: {e}")
        return False
