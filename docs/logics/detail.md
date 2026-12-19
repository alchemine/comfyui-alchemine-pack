# Process Tags 로직 상세

Process Tags 노드가 프롬프트를 다듬는 순서를 단계마다 적는다. 단계와 처리의 이름은 `logics.png` 와 같다. fixed 태그와 적힌 모양의 뜻은 `README.md` 맨 앞에 있다.

## 표기 맞추기

- 입력: text, fixed_tags
- 출력: fixed 태그가 앞선 프롬프트, 표기를 맞춘 fixed 태그
- 로직:
  1. BREAK와 가중치 표기 맞추기: `(BREAK:1.2)` 같은 BREAK 표기를 `BREAK` 로, 가중치 괄호를 `(태그:가중치)` 한 가지로 맞춤. text와 fixed_tags 모두 같은 방법. 예: `(fcomic_1to1000_pony)` → `(fcomic_1to1000_pony:1.1)`
  2. fixed 태그 앞으로: fixed_tags가 있으면 fixed 태그를 적힌 순서대로 맨 앞에 두고, text에서 fixed가 아닌 태그만 뒤에 이음. 뒤의 거르기는 앞에 있는 태그를 남기기 때문
- 외부 호출: 없음
- 실패 시 동작: fixed_tags가 비어 있으면 text의 순서 그대로

## 태그 거르기

- 입력: fixed 태그가 앞선 프롬프트, 표기를 맞춘 fixed 태그, blacklist_tags
- 출력: 복수형을 거른 프롬프트, 적힌 모양 표, filtered_tags_list
- 로직:
  1. 밑줄 바꾸기: replace_underscores가 켜져 있으면 프롬프트와 fixed 태그의 밑줄을 모두 공백으로 바꾸고, 밑줄이 든 fixed 태그마다 적힌 모양을 적은 표를 만듦. 아래 거르기는 모두 바뀐 모양으로 견주므로, 밑줄이 든 fixed 태그도 fixed로 알아봄. 예: `hcr_generator` → `hcr generator`, 표에 `hcr generator` → `hcr_generator`
  2. blacklist 거르기: filter_tags가 켜져 있으면 먼저 같은 태그가 두 번 나올 때 fixed 여부와 관계없이 뒤의 것을 빼고, fixed가 아닌 태그 중 blacklist_tags의 항목에 걸리는 태그를 뺌. 항목은 쉼표로 나눈 정규식이고, 태그 안의 어디에 걸려도 맞음. 예: 항목 `comic` 은 `comic strip` 과 `fcomic` 에 모두 걸림
  3. 상위 태그 거르기: filter_subtags가 켜져 있으면 fixed가 아닌 태그 중 다른 태그 안에 글자로 들어 있는 태그를 뺌. 예: `white dog` 이 있으면 `dog` 을 뺌
  4. 색 거르기: filter_colors가 켜져 있으면 같은 물건에 색이 둘 이상일 때 앞의 것만 남김. fixed 태그는 지우지 않지만 앞의 것으로 세므로, fixed 태그 뒤에 오는 fixed가 아닌 태그는 빠짐. 예: `red dress, blue dress` → `red dress`, 둘 다 fixed면 둘 다 남음
  5. 복수형 거르기: filter_plurals가 켜져 있으면 s 하나만 다른 두 태그 중 앞의 것만 남김. fixed 태그는 색 거르기와 같은 방법으로 다룸. 예: `arm up, arms up` → `arm up`, 둘 다 fixed면 둘 다 남음
  6. 처리 2~5에서 뺀 태그는 처리마다 한 칸씩 filtered_tags_list에 이어 붙임. 같은 태그라 뺀 것은 넣지 않음
- 외부 호출: 없음
- 실패 시 동작: 스위치가 꺼진 처리는 프롬프트를 그대로 넘김. blacklist_tags의 항목이 정규식으로 잘못되면 그 항목을 글자 그대로 찾음

## 출력 만들기

- 입력: 복수형을 거른 프롬프트, 적힌 모양 표
- 출력: processed_text
- 로직:
  1. BREAK 넣기: auto_break가 켜져 있고 clip 입력이 이어져 있으면 구간이 CLIP 토큰 75개를 넘을 때만 BREAK를 넣어 앞부분을 75개 이하에서 가장 길게 남기고, 아니면 입력에 있던 BREAK를 원래 앞뒤 공백 그대로 되돌림
  2. 적힌 모양 돌려놓기: 프롬프트를 BREAK와 쉼표로 나눠, 적힌 모양 표에 있는 태그만 적힌 모양으로 바꿈. 예: fixed `hcr_generator` 와 text의 `hcr generator` 는 밑줄 바꾸기 뒤 같은 태그가 되어 blacklist 거르기에서 하나만 남고, 여기서 `hcr_generator` 로 돌아감
- 외부 호출: 없음
- 실패 시 동작: replace_underscores가 꺼져 있으면 표가 비어 아무것도 바꾸지 않음
