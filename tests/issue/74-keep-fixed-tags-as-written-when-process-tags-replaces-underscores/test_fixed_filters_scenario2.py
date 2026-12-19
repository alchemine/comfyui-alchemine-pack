"""
### 이슈
1. Process Tags 의 색 거르기와 복수형 거르기가 fixed_tags 에 든 태그도 지운다.

### 원인 분석
1. FilterColors 와 FilterPlurals 는 fixed_tags 를 받지 않아, 앞의 태그와 색이나 s 만 다르면 fixed 태그여도 지운다.

### 솔루션
1. 두 거르기가 fixed_tags 를 받아 fixed 태그는 지우지 않는다. fixed 태그도 앞 태그로 세어, 뒤에 오는 fixed 가 아닌 태그는 지금처럼 지운다.

### 테스트
1. 사용자가 하는 일: text 와 fixed_tags 를 주고 Process Tags 를 기본 위젯으로 돌린다.
2. 예제 10건: 2026-12-19 워크플로의 TagsGenerator 출력(CLOTHES)과 composition 와일드카드의 `frame`, `frames` 를 기준으로 한 축씩 바꾼다.
    - fixed 태그가 남는다: 색이 다른 옷, 가중치, 밑줄, BREAK 너머, s 만 다른 두 태그
    - 고칠 대상이 아니라 그대로여야 하는 것: fixed 태그 뒤의 fixed 가 아닌 태그는 지워진다(색, 복수형), fixed 태그가 없으면 이전과 같다(색, 복수형), filter_colors 를 끄면 거르지 않는다
3. 통과 조건: 예제마다 적은 출력과 같다.
"""

import pytest

from .conftest import split

# TagsGenerator output in the user's workflow on 2026-12-19 (image 04915, node 146)
CLOTHES = (
    "on one knee, black pants, sneakers, grey pants, red pants, black coat, black shirt"
)

CASES = [
    ("colours", CLOTHES, CLOTHES, {}, CLOTHES),
    (
        "weighted",
        "(black pants:1.2), grey pants",
        "(black pants:1.2), grey pants",
        {},
        "(black pants:1.2), grey pants",
    ),
    (
        "underscored",
        "black_pants, grey_pants",
        "black_pants, grey_pants",
        {},
        "black_pants, grey_pants",
    ),
    (
        "across BREAK",
        "black pants BREAK grey pants",
        "black pants BREAK grey pants",
        {},
        "black pants BREAK grey pants",
    ),
    ("plurals", "frame, frames", "frame, frames", {}, "frame, frames"),
    (
        "unfixed colour after a fixed one",
        "black pants, grey pants",
        "black pants",
        {},
        "black pants",
    ),
    ("unfixed plural after a fixed one", "frame, frames", "frame", {}, "frame"),
    (
        "colours without fixed tags",
        CLOTHES,
        "",
        {},
        "on one knee, black pants, sneakers, black coat, black shirt",
    ),
    # without fixed tags "frame" goes first, as a subtag of "frames"
    ("plurals without fixed tags", "frame, frames", "", {}, "frames"),
    (
        "filter_colors off",
        "black pants, grey pants",
        "",
        {"filter_colors": False},
        "black pants, grey pants",
    ),
]


@pytest.mark.parametrize(
    "text, fixed, switches, expected",
    [c[1:] for c in CASES],
    ids=[c[0] for c in CASES],
)
def test_colour_and_plural_filters_keep_fixed_tags(
    process, text, fixed, switches, expected
):
    assert split(process(text, fixed, "", **switches)) == split(expected)
