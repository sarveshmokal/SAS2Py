"""
Unit tests for backend/services/post_processor.py

Run: pytest tests/unit/test_post_processor.py -v
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from backend.services.post_processor import PostProcessor


@pytest.fixture
def processor():
    return PostProcessor()


# ── FIM Token Removal ────────────────────────────────────

class TestFIMTokenRemoval:

    def test_removes_fim_prefix(self, processor):
        code = "<|fim_prefix|>import pandas as pd\ndf = pd.DataFrame()"
        result = processor.clean(code)
        assert "<|fim_prefix|>" not in result

    def test_removes_fim_suffix(self, processor):
        code = "import pandas as pd<|fim_suffix|>"
        result = processor.clean(code)
        assert "<|fim_suffix|>" not in result

    def test_removes_fim_middle(self, processor):
        code = "import pandas as pd<|fim_middle|>\ndf = pd.DataFrame()"
        result = processor.clean(code)
        assert "<|fim_middle|>" not in result

    def test_clean_code_unchanged(self, processor):
        code = "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2, 3]})"
        result = processor.clean(code)
        assert "import pandas as pd" in result
        assert "pd.DataFrame" in result


# ── SAS Code Leak Removal ────────────────────────────────

class TestSASLeakRemoval:

    def test_removes_proc_sort(self, processor):
        code = "proc sort data=mydata; by name; run;\nimport pandas as pd\ndf = df.sort_values('name')"
        result = processor.clean(code)
        assert "proc sort" not in result.lower()

    def test_removes_run_statement(self, processor):
        code = "import pandas as pd\ndf = df.sort_values('name')\nrun;"
        result = processor.clean(code)
        lines = [l.strip() for l in result.strip().split("\n") if l.strip()]
        assert "run;" not in lines


# ── Markdown Code Fence Removal ──────────────────────────

class TestMarkdownFenceRemoval:

    def test_removes_python_fence(self, processor):
        code = "```python\nimport pandas as pd\ndf = pd.DataFrame()\n```"
        result = processor.clean(code)
        assert "```" not in result
        assert "import pandas as pd" in result

    def test_removes_generic_fence(self, processor):
        code = "```\nimport pandas as pd\n```"
        result = processor.clean(code)
        assert "```" not in result

    def test_no_fence_unchanged(self, processor):
        code = "import pandas as pd\ndf = pd.DataFrame()"
        result = processor.clean(code)
        assert "import pandas as pd" in result


# ── Trailing Explanation Removal ─────────────────────────

class TestTrailingExplanation:

    def test_removes_note_explanation(self, processor):
        code = (
            "import pandas as pd\n"
            "df = pd.read_csv('data.csv')\n"
            "\n"
            "Note: This translation assumes the data file exists in the current directory."
        )
        result = processor.clean(code)
        assert "Note:" not in result
        assert "import pandas as pd" in result

    def test_removes_additionally_explanation(self, processor):
        code = (
            "import pandas as pd\n"
            "df = pd.read_csv('data.csv')\n"
            "\n"
            "Additionally, consider using try-except blocks for error handling."
        )
        result = processor.clean(code)
        assert "Additionally" not in result
        assert "import pandas as pd" in result

    def test_keeps_code_comments(self, processor):
        code = "import pandas as pd\n# Read the data\ndf = pd.read_csv('data.csv')"
        result = processor.clean(code)
        assert "# Read the data" in result


# ── Empty and Edge Cases ─────────────────────────────────

class TestEdgeCases:

    def test_empty_string(self, processor):
        result = processor.clean("")
        assert result == ""

    def test_whitespace_only(self, processor):
        result = processor.clean("   \n\n   ")
        assert result.strip() == ""

    def test_only_imports(self, processor):
        code = "import pandas as pd\nimport numpy as np"
        result = processor.clean(code)
        assert "import pandas as pd" in result
        assert "import numpy as np" in result

# Unit tests by Akshata Hate
