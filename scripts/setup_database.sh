#!/bin/bash
# ============================================================
# SAS2Py — Database Setup Script
# ============================================================
# Sets up PostgreSQL with pgvector extension and creates the
# required database schema for the SAS2Py translator.
#
# Prerequisites:
#   - PostgreSQL 16+ installed
#   - pgvector extension available
#
# Usage:
#   bash scripts/setup_database.sh
# ============================================================

set -e

# Load .env if it exists
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

DB_HOST="${DB_HOST:-localhost}"
DB_PORT="${DB_PORT:-5432}"
DB_NAME="${DB_NAME:-sas_translator}"
DB_USER="${DB_USER:-postgres}"

echo "============================================================"
echo "  SAS2Py — Database Setup"
echo "============================================================"
echo "  Host: $DB_HOST:$DB_PORT"
echo "  Database: $DB_NAME"
echo "  User: $DB_USER"
echo "============================================================"
echo ""

# Step 1: Create database (ignore error if exists)
echo "Step 1/4: Creating database '$DB_NAME'..."
createdb -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" "$DB_NAME" 2>/dev/null \
    && echo "  Database created" \
    || echo "  Database already exists (OK)"

# Step 2: Enable pgvector extension
echo "Step 2/4: Enabling pgvector extension..."
psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" \
    -c "CREATE EXTENSION IF NOT EXISTS vector;" 2>/dev/null
echo "  pgvector enabled"

# Step 3: Run schema migration
echo "Step 3/4: Applying database schema..."
SCHEMA_FILE="database/migrations/001_initial_schema.sql"
if [ -f "$SCHEMA_FILE" ]; then
    psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" \
        -f "$SCHEMA_FILE" 2>/dev/null || true

    # Add columns that may not be in the base migration
    psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" <<EOF 2>/dev/null
        ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS model_used TEXT;
        ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS rag_examples_used INTEGER;
        ALTER TABLE feedback ADD COLUMN IF NOT EXISTS comment TEXT;
        ALTER TABLE code_translations ADD COLUMN IF NOT EXISTS sas_category TEXT;
        ALTER TABLE code_translations ADD COLUMN IF NOT EXISTS complexity TEXT;
        ALTER TABLE code_translations ADD COLUMN IF NOT EXISTS sas_code_tsv TSVECTOR;
EOF
    echo "  Schema applied"
else
    echo "  WARNING: Schema file not found at $SCHEMA_FILE"
fi

# Step 4: Verify
echo "Step 4/4: Verifying setup..."
ROW_COUNT=$(psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" \
    -t -c "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='public';" 2>/dev/null | tr -d ' ')
echo "  Tables found: $ROW_COUNT"

echo ""
echo "============================================================"
echo "  Database setup complete!"
echo ""
echo "  Next steps:"
echo "    1. Load training data:"
echo "       python scripts/load_data.py"
echo ""
echo "    2. Start the API:"
echo "       uvicorn backend.main:app --reload --port 8000"
echo ""
echo "    3. Start the UI:"
echo "       streamlit run frontend/app.py"
echo "============================================================"
