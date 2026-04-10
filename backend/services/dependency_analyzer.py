"""
dependency_analyzer.py — Layer 2: Business Logic → Worker Service
=================================================================
Detects SAS macros, datasets, libraries, and external dependencies
in input SAS code and generates warnings for the translator.
"""

import re
import logging

logger = logging.getLogger(__name__)


class DependencyAnalyzer:
    """
    Analyzes SAS code for dependencies that may affect translation accuracy.

    Detects:
    - Macro references (%macro_name, &macro_var)
    - Library references (libname, libref.dataset)
    - External file paths
    - Remote execution (rsubmit/endrsubmit)
    - SAS-specific features without direct Python equivalents
    """

    # Patterns for dependency detection
    MACRO_CALL_PATTERN = re.compile(r"%(\w+)\s*\(", re.IGNORECASE)
    MACRO_VAR_PATTERN = re.compile(r"&(\w+)\.?", re.IGNORECASE)
    MACRO_DEF_PATTERN = re.compile(r"%macro\s+(\w+)", re.IGNORECASE)
    LIBNAME_PATTERN = re.compile(r"libname\s+(\w+)", re.IGNORECASE)
    FILE_PATH_PATTERN = re.compile(r'["\']([A-Za-z]:\\[^"\']+|/[^"\']+)["\']')
    RSUBMIT_PATTERN = re.compile(r"\brsubmit\b", re.IGNORECASE)
    PROC_PATTERN = re.compile(r"\bproc\s+(\w+)", re.IGNORECASE)

    # Built-in SAS macros/functions (not user-defined)
    BUILTIN_MACROS = {
        "let", "put", "if", "then", "else", "do", "end", "macro", "mend",
        "include", "sysfunc", "eval", "str", "nrstr", "quote", "nrquote",
        "upcase", "lowcase", "substr", "scan", "index", "length",
    }

    # SAS procs with well-known Python equivalents
    WELL_SUPPORTED_PROCS = {
        "sort", "sql", "export", "import", "print", "means", "freq",
        "summary", "transpose", "format", "contents",
    }

    def analyze(self, sas_code: str) -> list:
        """
        Analyze SAS code and return a list of warning messages.

        Args:
            sas_code: Raw SAS code string

        Returns:
            List of warning strings about detected dependencies
        """
        warnings = []
        code = sas_code.strip()

        # 1. Detect user-defined macro calls
        macro_calls = set(self.MACRO_CALL_PATTERN.findall(code))
        user_macros = macro_calls - self.BUILTIN_MACROS
        if user_macros:
            warnings.append(
                f"Custom macro calls detected: {', '.join(sorted(user_macros))}. "
                f"Macro definitions are not included - translation may be incomplete."
            )

        # 2. Detect macro variable references
        macro_vars = set(self.MACRO_VAR_PATTERN.findall(code))
        system_vars = {"sysjobid", "sysdate", "sysdate9", "systime", "sysenv",
                       "sysuserid", "sysprocessid", "sysver"}
        user_vars = macro_vars - system_vars
        if user_vars and len(user_vars) > 3:
            warnings.append(
                f"Multiple macro variables referenced ({len(user_vars)}). "
                f"Ensure all variable values are defined in Python."
            )

        # 3. Detect macro definitions
        macro_defs = self.MACRO_DEF_PATTERN.findall(code)
        if macro_defs:
            warnings.append(
                f"Macro definition(s) found: {', '.join(macro_defs)}. "
                f"These will be translated to Python functions."
            )

        # 4. Detect library references
        libnames = self.LIBNAME_PATTERN.findall(code)
        if libnames:
            warnings.append(
                f"Library references: {', '.join(libnames)}. "
                f"File paths need to be configured for your Python environment."
            )

        # 5. Detect file paths
        file_paths = self.FILE_PATH_PATTERN.findall(code)
        if file_paths:
            warnings.append(
                f"External file paths detected ({len(file_paths)}). "
                f"Verify paths exist in your Python environment."
            )

        # 6. Detect rsubmit (remote execution)
        if self.RSUBMIT_PATTERN.search(code):
            warnings.append(
                "RSUBMIT (remote execution) detected. "
                "Remote submission has no direct Python equivalent - "
                "code will be translated as local execution."
            )

        # 7. Detect uncommon/complex PROCs
        procs = set(self.PROC_PATTERN.findall(code.lower()))
        unsupported = procs - self.WELL_SUPPORTED_PROCS
        if unsupported:
            warnings.append(
                f"Specialized PROC(s): {', '.join(sorted(unsupported))}. "
                f"Translation may require manual review."
            )

        logger.info(f"Dependency analysis: {len(warnings)} warning(s)")
        return warnings


# =========================================================================
# Test
# =========================================================================
