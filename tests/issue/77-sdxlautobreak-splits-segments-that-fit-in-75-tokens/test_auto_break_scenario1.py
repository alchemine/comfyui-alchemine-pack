"""SDXLAutoBreak splits a segment only when it overflows 75 tokens, and fills
the first piece up to 75.

Issue
- A segment of exactly 75 tokens is split.
- A longer segment is split before 75: its first piece stops at 74 tokens even
  when the next tag would end it at 75.

Cause
- Only the first 77 token chunk is counted, so 75 means "fits or overflows" and
  the prefix is kept under 75.

Solution
- Count every chunk; split above 75 and keep the longest prefix of at most 75.

Verification
- The user runs a segment of 70 to 85 tokens through SDXLAutoBreak.
- Input: comma-separated tags of n tokens; only n changes.
- Pass: up to 75 tokens the segment is unchanged; above 75 it is split, every
  piece has at most 75 tokens, and the first piece could not take the next tag
  (74 or 75 tokens).
"""

import pytest

from .conftest import tags, words


@pytest.mark.parametrize("n", range(70, 86))
def test_split_only_above_75(auto_break, n):
    text = tags(n)
    out = auto_break(text)

    if n <= 75:
        assert out == text
        return
    pieces = out.split("BREAK")
    assert len(pieces) == 2
    assert all(len(words(p)) <= 75 for p in pieces)
    assert len(words(pieces[0])) >= 74
    assert out.replace("\n\nBREAK\n", ", ") == text
