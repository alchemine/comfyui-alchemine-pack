"""
### 이슈
1. Process Tags 에서 replace_underscores 를 켜면 fixed_tags 에 든 태그의 밑줄이 공백으로 바뀌고, blacklist 에 걸린 fixed 태그가 지워진다.

### 원인 분석
1. 밑줄을 텍스트에서만 바꾸고 fixed_tags 에서는 바꾸지 않아, 바뀐 태그가 fixed_tags 와 글자가 달라져 보호를 잃는다.

### 솔루션
1. fixed_tags 도 같은 모양으로 바꿔 견주고, 출력에서는 fixed 태그를 적힌 모양으로 돌려놓는다.

### 테스트
1. 사용자가 하는 일: 밑줄이 든 태그(LoRA 트리거, 작가 이름)를 text 와 fixed_tags 에 함께 넣고 Process Tags 를 기본 위젯으로 돌린다.
2. 예제 6건 (conftest): 사용자가 보고한 입력(SPEECH_BUBBLE), 2026-12-19 실행 입력(SILENT_COMIC), artists 와일드카드의 작가 트리거 4개
3. blacklist 는 사용자 blacklist 에서 이 입력에 걸리는 항목(BLACKLIST)
4. 통과 조건: 출력이 입력과 글자까지 같다.
"""

import pytest

from .conftest import ARTIST_TRIGGERS, SILENT_COMIC, SPEECH_BUBBLE, split


@pytest.mark.parametrize("text", [SPEECH_BUBBLE, SILENT_COMIC, *ARTIST_TRIGGERS])
def test_fixed_tags_come_back_as_written(process, text):
    assert split(process(text, text)) == split(text)
