"""
Unit tests for backend/services/dependency_analyzer.py

Run: pytest tests/unit/test_dependency_analyzer.py -v
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from backend.services.dependency_analyzer import DependencyAnalyzer


@pytest.fixture
def analyzer():
    return DependencyAnalyzer()


# ── SAS Construct Detection ──────────────────────────────

class TestConstructDetection:

    def test_proc_sql_no_specialized_warning(self, analyzer):
        """PROC SQL is well-supported, should not produce specialized proc warnings."""
        sas = "proc sql;\n  create table out as\n  select * from mydata;\nquit;"
        result = analyzer.analyze(sas)
        assert isinstance(result, list)
        specialized_warnings = [w for w in result if "specialized" in w.lower()]
        assert len(specialized_warnings) == 0

    def test_detects_macro_definition(self, analyzer):
        sas = "%macro test(param);\n  data out; set &param.; run;\n%mend test;"
        result = analyzer.analyze(sas)
        assert isinstance(result, list)
        assert any("macro" in w.lower() for w in result)

    def test_detects_rsubmit(self, analyzer):
        sas = "rsubmit;\n  proc sort data=mydata; by name; run;\nendrsubmit;"
        result = analyzer.analyze(sas)
        assert isinstance(result, list)
        assert any("rsubmit" in w.lower() or "remote" in w.lower() for w in result)

    def test_detects_libname(self, analyzer):
        sas = "libname mylib '/data/sas/library';"
        result = analyzer.analyze(sas)
        assert isinstance(result, list)
        assert any("library" in w.lower() or "mylib" in w.lower() for w in result)

    def test_detects_unsupported_proc(self, analyzer):
        sas = "proc logistic data=mydata;\n  model y = x1 x2;\nrun;"
        result = analyzer.analyze(sas)
        assert isinstance(result, list)
        assert any("logistic" in w.lower() or "specialized" in w.lower() for w in result)

    def test_empty_code_returns_list(self, analyzer):
        result = analyzer.analyze("")
        assert isinstance(result, list)

    def test_simple_proc_sort_no_specialized_warnings(self, analyzer):
        sas = "proc sort data=mydata; by name; run;"
        result = analyzer.analyze(sas)
        assert isinstance(result, list)
        specialized_warnings = [w for w in result if "specialized" in w.lower()]
        assert len(specialized_warnings) == 0

    def test_plain_python_handled_gracefully(self, analyzer):
        code = "import pandas as pd\ndf = pd.DataFrame()"
        result = analyzer.analyze(code)
        assert isinstance(result, list)

    def test_multiple_macro_variables(self, analyzer):
        sas = "&var1. &var2. &var3. &var4. &var5."
        result = analyzer.analyze(sas)
        assert isinstance(result, list)
        assert any("variable" in w.lower() for w in result)

    def test_file_path_detection(self, analyzer):
        sas = "proc export data=mydata outfile='/home/user/output.csv' dbms=csv; run;"
        result = analyzer.analyze(sas)
        assert isinstance(result, list)
        assert any("file" in w.lower() or "path" in w.lower() for w in result)

# Unit tests by Akshata Hate
