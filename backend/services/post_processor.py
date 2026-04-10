"""
post_processor.py — Post-Processing Pipeline for LLM Output
============================================================
Cleans raw model output to improve syntax validity and code quality.

8-step pipeline (from chunking experiments) + preamble removal:
    1. Truncate at FIM tokens (model artifacts)
    2. Remove SAS code leaks (model confusion)
    3. Remove trailing incomplete lines
    4. Remove multiple blank lines
    5. Extract Python from prompt echoes
    6. Remove markdown code fences
    7. Remove non-Python preamble lines
    8. Remove trailing non-code explanation lines

Impact (from experiments):
    - Syntax validity: 70% → 95% (+25%)
    - CodeBLEU: 0.3058 → 0.3730 (+22%)

Architecture: Layer 2 → Post-Processor → called by Translation Service
"""

import re
import logging

logger = logging.getLogger(__name__)


class PostProcessor:
    """
    Cleans raw LLM output to produce valid Python code.
    Designed for code-generation models (DeepSeek, Qwen, CodeLlama, etc.)
    """

    # FIM (Fill-in-the-Middle) tokens that models leak
    FIM_TOKENS = [
        "<|fim_middle|>",
        "<|fim_suffix|>",
        "<|fim_prefix|>",
        "<|endoftext|>",
        "<|end|>",
        "<|im_end|>",
        "<|im_start|>",
        "<|EOT|>",
        "<|file_sep|>",
        "<|repo_name|>",
        "</s>",
        "<s>",
        "<pad>",
    ]

    # SAS patterns that should NOT appear in Python output
    SAS_PATTERNS = [
        r"^\s*%let\s+",          # %let macro variable
        r"^\s*%macro\s+",        # %macro definition
        r"^\s*%mend\s*;",        # %mend
        r"^\s*%include\s+",      # %include
        r"^\s*proc\s+\w+",       # proc anything
        r"^\s*data\s+\w+\s*;",   # data step
        r"^\s*run\s*;",          # run;
        r"^\s*quit\s*;",         # quit;
        r"^\s*data\s+_null_\s*;",  # data _null_;
        r"^\s*rsubmit\s*;",      # rsubmit;
        r"^\s*endrsubmit\s*;",   # endrsubmit;
        r"^\s*libname\s+",       # libname
        r"^\s*options\s+",       # options
    ]

    # Prompt echo markers — model may repeat these from the prompt
    PROMPT_MARKERS = [
        "# Python Code:",
        "# Python:",
        "# SAS Code:",
        "# SAS:",
        "# Task:",
        "# Translate:",
        "# Reference examples:",
        "# Example 1:",
        "# Example 2:",
        "# Maintain exact variable names",
    ]

    # Trailing explanation patterns — text that appears after code ends
    TRAILING_PATTERNS = [
        r"^Note[:\s]",
        r"^This (translation|code|script|function|implementation)",
        r"^The (above|provided|following|translated|generated)",
        r"^In (this|the above|real|practice)",
        r"^Please (note|review|adapt|ensure|be aware)",
        r"^Additionally",
        r"^Furthermore",
        r"^Also[,\s]",
        r"^However[,\s]",
        r"^Remember",
        r"^Keep in mind",
        r"^You (can|may|should|might|could)",
        r"^For (example|instance|simplicity|more)",
        r"^Depending on",
        r"^If (you|the|needed|necessary|required)",
        r"^Make sure",
        r"^This (is|was|will|should)",
        r"^---",
        r"^=+$",
        r"^#+\s*Export",
        r"^#+\s*End of",
        r"^#+\s*SAS Code",
    ]

    def clean(self, raw_output: str) -> str:
        """
        Apply the full 8-step cleaning pipeline.

        Args:
            raw_output: Raw text from model.generate()

        Returns:
            Cleaned Python code string
        """
        if not raw_output or not raw_output.strip():
            return ""

        original = raw_output
        text = raw_output

        # Step 1: Truncate at FIM tokens
        text = self._truncate_at_fim(text)

        # Step 2: Remove SAS code leaks
        text = self._remove_sas_leaks(text)

        # Step 3: Remove trailing incomplete lines
        text = self._remove_incomplete_lines(text)

        # Step 4: Remove multiple blank lines
        text = self._clean_blank_lines(text)

        # Step 5: Extract Python from prompt echoes
        text = self._extract_from_prompt_echo(text)

        # Step 6: Remove markdown code fences
        text = self._remove_code_fences(text)

        # Step 7: Remove non-Python preamble lines
        text = self._remove_preamble(text)

        # Step 8: Remove trailing non-code explanation lines
        text = self._remove_trailing_explanation(text)

        # Final strip
        text = text.strip()

        # Log if cleaning changed the output
        if text != original.strip():
            logger.info(
                f"Post-processing: {len(original)} → {len(text)} chars "
                f"(removed {len(original) - len(text)} chars)"
            )

        return text

    def _truncate_at_fim(self, text: str) -> str:
        """Step 1: Truncate at any FIM/special token."""
        for token in self.FIM_TOKENS:
            if token in text:
                text = text[:text.index(token)]
        return text

    def _remove_sas_leaks(self, text: str) -> str:
        """Step 2: Remove lines that contain SAS code patterns."""
        lines = text.split("\n")
        clean_lines = []

        for line in lines:
            is_sas = False
            for pattern in self.SAS_PATTERNS:
                if re.match(pattern, line, re.IGNORECASE):
                    is_sas = True
                    logger.debug(f"Removed SAS leak: {line.strip()[:60]}")
                    break
            if not is_sas:
                clean_lines.append(line)

        return "\n".join(clean_lines)

    def _remove_incomplete_lines(self, text: str) -> str:
        """Step 3: Remove trailing line if it ends with an incomplete token."""
        incomplete_endings = ("(", ",", "\\", "|", "&", "+", "-", "=")

        lines = text.rstrip().split("\n")

        # Remove trailing incomplete lines (up to 2 from the end)
        removed = 0
        while lines and removed < 2:
            last_line = lines[-1].rstrip()
            if last_line and last_line.endswith(incomplete_endings):
                lines.pop()
                removed += 1
            else:
                break

        return "\n".join(lines)

    def _clean_blank_lines(self, text: str) -> str:
        """Step 4: Collapse multiple blank lines into single blank lines."""
        return re.sub(r"\n{3,}", "\n\n", text)

    def _extract_from_prompt_echo(self, text: str) -> str:
        """Step 5: If model echoed the prompt, extract only the Python part."""
        # Check if any prompt marker appears in the output
        for marker in self.PROMPT_MARKERS:
            if marker in text:
                # Find the LAST occurrence of "# Python Code:" or "# Python:"
                python_markers = ["# Python Code:", "# Python:"]
                last_pos = -1
                for pm in python_markers:
                    pos = text.rfind(pm)
                    if pos > last_pos:
                        last_pos = pos

                if last_pos >= 0:
                    # Extract everything after the last Python marker
                    after_marker = text[last_pos:]
                    # Skip the marker line itself
                    lines = after_marker.split("\n", 1)
                    if len(lines) > 1:
                        text = lines[1]
                    break

        return text

    def _remove_code_fences(self, text: str) -> str:
        """Step 6: Remove markdown code fences."""
        # Remove opening fence: ```python or ```
        text = re.sub(r"^```(?:python)?\s*\n?", "", text, flags=re.MULTILINE)
        # Remove closing fence: ```
        text = re.sub(r"\n?```\s*$", "", text, flags=re.MULTILINE)
        return text

    def _remove_preamble(self, text: str) -> str:
        """Step 7: Remove non-Python preamble/commentary lines before actual code.
        
        Models often output lines like:
          (same as above)
          (using Pandas for simplicity)
          Here is the Python translation:
          Sure, here's the code:
        """
        lines = text.split("\n")
        clean_lines = []
        code_started = False

        for line in lines:
            stripped = line.strip()

            if code_started:
                # Once code starts, keep everything
                clean_lines.append(line)
                continue

            # Detect actual Python code (not preamble)
            if self._is_python_line(stripped):
                code_started = True
                clean_lines.append(line)
            else:
                # Skip preamble lines
                if stripped:
                    logger.debug(f"Removed preamble: {stripped[:60]}")

        return "\n".join(clean_lines)

    def _remove_trailing_explanation(self, text: str) -> str:
        """Step 8: Remove trailing non-code explanation lines after code ends.

        Models like Llama often append explanation text after the code block:
          Note: The provided SAS code is not fully translated...
          This translation maintains the same logic...
          Additionally, consider using try-except blocks...
        """
        lines = text.split("\n")

        # Walk backwards and find where the trailing explanation starts
        last_code_line = len(lines)
        for i in range(len(lines) - 1, -1, -1):
            stripped = lines[i].strip()
            if not stripped:
                continue
            # If it looks like code, stop here
            if self._is_python_line(stripped):
                last_code_line = i + 1
                break
            # If it matches a trailing explanation pattern, keep scanning back
            is_explanation = False
            for pattern in self.TRAILING_PATTERNS:
                if re.match(pattern, stripped, re.IGNORECASE):
                    is_explanation = True
                    logger.debug(f"Removed trailing explanation: {stripped[:60]}")
                    break
            if not is_explanation:
                # Not a known explanation pattern and not code — keep it
                last_code_line = i + 1
                break

        return "\n".join(lines[:last_code_line])

    @staticmethod
    def _is_python_line(line: str) -> bool:
        """Check if a line looks like actual Python code."""
        if not line:
            return False

        # Common Python starters
        python_starters = (
            "import ", "from ", "def ", "class ", "if ", "for ",
            "while ", "with ", "try:", "except", "return ",
            "print(", "raise ", "assert ", "yield ",
            "#",  # Python comments are valid code lines
        )
        if line.startswith(python_starters):
            return True

        # Variable assignment: something = ...
        if re.match(r"^[a-zA-Z_]\w*\s*=", line):
            return True

        # Function/method call: something(...)
        if re.match(r"^[a-zA-Z_]\w*[\.\[(\s]", line):
            return True

        return False


# =========================================================================
# Test
# =========================================================================
