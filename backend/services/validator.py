"""
validator.py — Layer 2: Business Logic → Worker Service
=======================================================
Validates generated Python code for syntax correctness
and common SAS→Python translation issues.
"""

import ast
import re
import logging

logger = logging.getLogger(__name__)


class Validator:
    """
    Validates generated Python code.

    Checks:
    1. Python syntax validity (AST parsing)
    2. Missing imports detection
    3. Leftover SAS syntax detection
    """

    # Common imports that should be present based on code patterns
    IMPORT_PATTERNS = {
        r"\bpd\.": "pandas",
        r"\bnp\.": "numpy",
        r"\.to_excel\(": "pandas",
        r"\.to_csv\(": "pandas",
        r"\.read_sas\(": "pandas",
        r"\blogging\.": "logging",
        r"\bos\.": "os",
        r"\bre\.": "re",
        r"\bdatetime\b": "datetime",
    }

    def validate(self, python_code: str) -> dict:
        """
        Validate generated Python code.

        Args:
            python_code: The generated Python code string

        Returns:
            dict with keys:
                - valid: bool — True if code is syntactically valid
                - errors: list[str] — Syntax errors found
                - warnings: list[str] — Potential issues (non-blocking)
        """
        errors = []
        warnings = []

        if not python_code or not python_code.strip():
            return {"valid": False, "errors": ["Empty code generated"], "warnings": []}

        # 1. Check syntax validity
        syntax_ok, syntax_error = self._check_syntax(python_code)
        if not syntax_ok:
            errors.append(f"Syntax error: {syntax_error}")

        # 2. Check for missing imports
        missing = self._check_imports(python_code)
        for lib in missing:
            warnings.append(f"Possibly missing import: {lib}")

        # 3. Check for leftover SAS syntax
        sas_warnings = self._check_sas_remnants(python_code)
        warnings.extend(sas_warnings)

        result = {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        }

        logger.info(
            f"Validation: valid={result['valid']}, "
            f"{len(errors)} error(s), {len(warnings)} warning(s)"
        )
        return result

    def _check_syntax(self, code: str) -> tuple:
        """Check if the Python code is syntactically valid using AST."""
        try:
            ast.parse(code)
            return True, ""
        except SyntaxError as e:
            return False, f"Line {e.lineno}: {e.msg}"

    def _check_imports(self, code: str) -> list:
        """Detect potentially missing imports based on code patterns."""
        missing = []
        # Gather all import lines
        import_text = " ".join(
            line.strip() for line in code.split("\n")
            if line.strip().startswith(("import ", "from "))
        )

        for pattern, library in self.IMPORT_PATTERNS.items():
            if re.search(pattern, code):
                if library not in import_text:
                    if library not in missing:
                        missing.append(library)

        return missing

    def _check_sas_remnants(self, code: str) -> list:
        """Check for leftover SAS syntax in generated Python."""
        warnings = []

        sas_patterns = [
            (r"^\s*run\s*;", "SAS 'run;' statement found in Python output"),
            (r"^\s*quit\s*;", "SAS 'quit;' statement found in Python output"),
            (r"^\s*proc\s+\w+", "SAS 'proc' statement found in Python output"),
            (r"^\s*%\w+\s*\(", "SAS macro call found in Python output"),
            (r"&\w+\.", "SAS macro variable reference (&var.) found in Python output"),
        ]

        for line in code.split("\n"):
            stripped = line.strip()
            # Skip comments and strings
            if stripped.startswith("#") or stripped.startswith(("'", '"')):
                continue

            for pattern, msg in sas_patterns:
                if re.search(pattern, stripped, re.IGNORECASE):
                    if msg not in warnings:
                        warnings.append(msg)

        return warnings


# =========================================================================
# Test
# =========================================================================
