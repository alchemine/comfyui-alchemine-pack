"""SDXLAutoBreak splits off the last tag of a segment that fits in 75 tokens.

Issue
- The user's quality line ends in "..., absurdres, 4k, uhd". In every run of
  2026-12-20 (outputs 00925-00933) the segment was exactly 75 CLIP tokens, and
  SDXLAutoBreak still wrote "..., 4k BREAK uhd": 72 tokens, then 2.

Cause
- SDXLAutoBreak counts only the first 77 token chunk that ComfyUI returns, so a
  count of 75 is either a segment that fits or one that overflows. It treats 75
  as overflow and keeps a prefix of at most 74 tokens.

Solution
- Count the tokens of every chunk, split only above 75 and keep up to 75.

Verification
- The user runs the prompt through SDXLAutoBreak.
- Input: a segment of exactly 75 tokens ending in the user's quality tags, with
  a last tag of 1 to 5 tokens (the real runs' prompts are not written here).
- Pass: the segment comes back unchanged, without BREAK.
"""

import pytest

from .conftest import tags, words

QUALITY = "detailed fingernails, masterpiece, best, amazing, highres, absurdres, 4k"
LAST_TAGS = ["uhd", "ultra hd", "ultra high res", "very high res image", "a b c d e"]


@pytest.mark.parametrize("last", LAST_TAGS)
def test_segment_of_75_tokens_stays_whole(auto_break, last):
    tail = f"{QUALITY}, {last}"
    text = f"{tags(75 - len(words(tail)) - 1)}, {tail}"
    assert len(words(text)) == 75

    assert auto_break(text) == text
