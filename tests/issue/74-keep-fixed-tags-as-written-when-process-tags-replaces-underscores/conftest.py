import pytest

# Input of the user's run on 2026-12-19 (image 04915, node 148): one line of
# the composition wildcard, whose last two tags are LoRA trigger words. The
# same line's other branch writes "comic, speech bubble".
SILENT_COMIC = (
    "multiple views, dynamic pose, frame, silent comic, focus line, "
    "comic expression, sound effects, hcr_generator, fcomic_1to1000_pony"
)
SPEECH_BUBBLE = (
    "multiple views, dynamic pose, frame, comic, speech bubble, focus line, "
    "comic expression, sound effects, hcr_generator, fcomic_1to1000_pony"
)
# Artist trigger words of the artists wildcard that carry an underscore.
ARTIST_TRIGGERS = ["nyalia_2025", "xi410_type1", "yukihotaru_type1", "lucifel99_type1"]

# The entries of the user's blacklist (__blacklist/common__) that these
# inputs run into: "comic" inside "fcomic", "20" inside "nyalia 2025".
BLACKLIST = "comic, koma, frame, 20"


def split(text):
    return [t.strip() for t in text.split(",") if t.strip()]


@pytest.fixture
def process(pack):
    def run(text, fixed_tags, blacklist=BLACKLIST, **switches):
        return pack("prompt").ProcessTags.execute(
            text=text, blacklist_tags=blacklist, fixed_tags=fixed_tags, **switches
        )[0]

    return run
