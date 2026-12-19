"""SDXLTokenAnalyzer shows every token of a segment over 75 tokens.

Issue
- A segment over 75 tokens shows only its first 75 tokens, and its count is
  75, so the Token length display cannot tell that it overflows.

Cause
- The analyzer reads only the first 77 token chunk that ComfyUI returns.

Solution
- Read the tokens of every chunk.

Verification
- The user runs a segment of 70 to 85 tokens through SDXLTokenAnalyzer.
- Input: comma-separated tags of n tokens; only n changes.
- Pass: g and l both list n tokens and count n.
"""

import pytest

from .conftest import tags


@pytest.mark.parametrize("n", range(70, 86))
def test_counts_every_token(analyzer, n):
    g_tokens, g_count, l_tokens, l_count = analyzer(tags(n))

    assert (g_count, l_count) == (str(n), str(n))
    assert len(g_tokens.split(" | ")) == n
    assert len(l_tokens.split(" | ")) == n
