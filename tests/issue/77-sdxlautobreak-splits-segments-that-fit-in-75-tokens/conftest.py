import re
import types

import pytest

START, END, PAD = 49406, 49407, 0
CHUNK = 75


def words(text):
    return re.findall(r"\w+|[^\w\s]", text)


def clip_tokenizer(pad):
    return types.SimpleNamespace(
        start_token=START,
        end_token=END,
        pad_token=pad,
        untokenize=lambda pairs: [(p, f"t{p[0]}</w>") for p in pairs],
    )


class ChunkedClip:
    """One token per word or punctuation mark, chunked the way ComfyUI does.

    ComfyUI's CLIP.tokenize returns every 77 token chunk: a start token, up to
    75 tokens, an end token and padding. A text of exactly 75 tokens is one
    chunk; the 76th token starts a second one. clip_g pads with 0, clip_l with
    the end token.
    """

    tokenizer = types.SimpleNamespace(
        clip_g=clip_tokenizer(PAD), clip_l=clip_tokenizer(END)
    )

    def tokenize(self, text):
        ids = [1000 + i for i in range(len(words(text)))]
        chunks = [ids[i : i + CHUNK] for i in range(0, len(ids), CHUNK)] or [[]]
        return {
            k: [
                [(START, 1.0)]
                + [(t, 1.0) for t in c]
                + [(END, 1.0)]
                + [(pad, 1.0)] * (CHUNK - len(c))
                for c in chunks
            ]
            for k, pad in (("g", PAD), ("l", END))
        }


def tags(n, start=0):
    """Comma-separated tags of exactly n tokens. Each tag is one token and each
    comma another; for an even n the first tag has two words."""
    names = [f"tag{start + i}" for i in range((n + 1) // 2)]
    if n % 2 == 0:
        names[0] = f"red tag{start}"
    return ", ".join(names)


@pytest.fixture
def auto_break(pack):
    return lambda text: pack("prompt").SDXLAutoBreak.execute(
        clip=ChunkedClip(), text=text
    )[0]


@pytest.fixture
def analyzer(pack):
    return lambda text: pack("prompt").SDXLTokenAnalyzer.execute(
        clip=ChunkedClip(), text=text
    )
