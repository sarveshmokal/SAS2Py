"""
Unit tests for backend/services/validator.py

Run: pytest tests/unit/test_validator.py -v
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from backend.services.validator import Validator


@pytest.fixture
def validator():
    return Validator()


# ── Syntax Validation ────────────────────────────────────

class TestSyntaxValidation:

    def test_valid_python_code(self, validator):
        code = "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2, 3]})"
        result = validator.validate(code)
        assert result["valid"] is True
        assert len(result["errors"]) == 0

    def test_invalid_python_syntax(self, validator):
        code = "def broken(\n    print('missing close paren'"
        result = validator.validate(code)
        assert result["valid"] is False
        assert len(result["errors"]) > 0
        assert "Syntax error" in result["errors"][0]

    def test_empty_code(self, validator):
        result = validator.validate("")
        assert result["valid"] is False
        assert "Empty code" in result["errors"][0]

    def test_whitespace_only(self, validator):
        result = validator.validate("   \n\n  ")
        assert result["valid"] is False

    def test_single_line_valid(self, validator):
        result = validator.validate("x = 42")
        assert result["valid"] is True

    def test_multiline_valid(self, validator):
        code = (
            "import pandas as pd\n"
            "import numpy as np\n"
            "\n"
            "df = pd.read_csv('data.csv')\n"
            "df = df.sort_values(by='name')\n"
            "print(df.head())\n"
        )
        result = validator.validate(code)
        assert result["valid"] is True

    def test_none_input(self, validator):
        result = validator.validate(None)
        assert result["valid"] is False


# ── Import Detection ─────────────────────────────────────

class TestImportDetection:

    def test_missing_pandas_import(self, validator):
        code = "df = pd.DataFrame({'a': [1]})"
        result = validator.validate(code)
        assert "pandas" in [w.split(": ")[-1] for w in result["warnings"]
                            if "missing import" in w.lower()]

    def test_pandas_import_present(self, validator):
        code = "import pandas as pd\ndf = pd.DataFrame({'a': [1]})"
        result = validator.validate(code)
        missing_imports = [w for w in result["warnings"] if "pandas" in w]
        assert len(missing_imports) == 0

    def test_missing_numpy_import(self, validator):
        code = "arr = np.array([1, 2, 3])"
        result = validator.validate(code)
        assert any("numpy" in w for w in result["warnings"])

    def test_numpy_import_present(self, validator):
        code = "import numpy as np\narr = np.array([1, 2, 3])"
        result = validator.validate(code)
        missing_numpy = [w for w in result["warnings"] if "numpy" in w and "missing" in w]
        assert len(missing_numpy) == 0

    def test_no_imports_needed(self, validator):
        code = "x = 1 + 2\nprint(x)"
        result = validator.validate(code)
        missing = [w for w in result["warnings"] if "missing import" in w.lower()]
        assert len(missing) == 0


# ── SAS Remnant Detection ────────────────────────────────

class TestSASRemnantDetection:

    def test_run_statement_detected(self, validator):
        code = "import pandas as pd\ndf = pd.DataFrame()\nrun;"
        result = validator.validate(code)
        assert any("run;" in w.lower() for w in result["warnings"])

    def test_quit_statement_detected(self, validator):
        code = "import pandas as pd\nquit;"
        result = validator.validate(code)
        assert any("quit;" in w.lower() for w in result["warnings"])

    def test_proc_statement_detected(self, validator):
        code = "import pandas as pd\nproc sort data=mydata;"
        result = validator.validate(code)
        assert any("proc" in w.lower() for w in result["warnings"])

    def test_macro_variable_detected(self, validator):
        code = "import pandas as pd\nx = &myvar."
        result = validator.validate(code)
        assert any("macro variable" in w.lower() for w in result["warnings"])

    def test_clean_code_no_sas_warnings(self, validator):
        code = (
            "import pandas as pd\n"
            "df = pd.read_csv('data.csv')\n"
            "df = df.sort_values(by='name').reset_index(drop=True)\n"
        )
        result = validator.validate(code)
        sas_warnings = [w for w in result["warnings"] if "SAS" in w]
        assert len(sas_warnings) == 0

    def test_sas_in_comment_not_flagged(self, validator):
        code = "# This was originally: proc sort data=mydata; by name; run;\nx = 1"
        result = validator.validate(code)
        sas_warnings = [w for w in result["warnings"] if "SAS" in w or "proc" in w.lower()]
        assert len(sas_warnings) == 0


# ── Result Structure ─────────────────────────────────────

class TestResultStructure:

    def test_result_has_all_keys(self, validator):
        result = validator.validate("x = 1")
        assert "valid" in result
        assert "errors" in result
        assert "warnings" in result

    def test_errors_is_list(self, validator):
        result = validator.validate("x = 1")
        assert isinstance(result["errors"], list)

    def test_warnings_is_list(self, validator):
        result = validator.validate("x = 1")
        assert isinstance(result["warnings"], list)

# Unit tests by Akshata Hate
