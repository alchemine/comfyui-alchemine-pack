# Process Tags 로직

Process Tags 노드는 프롬프트의 태그를 다듬는다. 밑줄을 공백으로 바꾸고, 지울 태그를 거르고, BREAK를 넣는다.

fixed_tags 위젯에 쉼표로 적은 태그 하나하나를 fixed 태그라고 부른다. fixed 태그는 어떤 거르기에도 지워지지 않고, 밑줄도 적힌 모양 그대로 나온다. 적힌 모양은 fixed_tags에 적은 글자에서 가중치 괄호 표기만 맞춘 것이다. 예: `(fcomic_1to1000_pony)` 는 `(fcomic_1to1000_pony:1.1)` 로 나온다.

![Process Tags 로직](logics.png)

Figure 1. Process Tags 로직.

단계마다 무엇을 하는지는 `detail.md` 에 있다.

## 표기 맞추기

- 입력: text, fixed_tags
- 하는 일: BREAK와 가중치 표기를 한 가지로 맞추고, fixed 태그를 맨 앞에 둔다. 뒤의 거르기는 앞에 있는 태그를 남기므로, fixed 태그가 앞에 있어야 fixed 태그와 부딪히는 다른 태그가 빠진다
- 출력: fixed 태그가 앞선 프롬프트

## 태그 거르기

- 입력: fixed 태그가 앞선 프롬프트, fixed 태그, blacklist_tags
- 하는 일: 밑줄을 공백으로 바꾼 뒤, fixed가 아닌 태그 중 blacklist에 걸리는 태그, 앞에 같은 태그가 있는 태그, 다른 태그 안에 글자로 들어 있는 상위 태그, 앞 태그와 색이나 복수형 s만 다른 태그를 뺀다. fixed 태그는 밑줄을 바꾼 모양으로 견주어 알아본다
- 출력: 거른 프롬프트, filtered_tags_list

## 출력 만들기

- 입력: 거른 프롬프트
- 하는 일: BREAK를 넣거나 원래 자리에 되돌리고, fixed 태그를 적힌 모양으로 돌려놓는다
- 출력: processed_text

## 실행 예시

- text: `multiple views, dynamic pose, frame, silent comic, focus line, comic expression, sound effects, hcr_generator, fcomic_1to1000_pony, hcr generator, grey pants, black pants`
- fixed_tags: `multiple views, dynamic pose, frame, silent comic, focus line, comic expression, sound effects, hcr_generator, fcomic_1to1000_pony, black pants`
- blacklist_tags: `comic, koma, frame, 20`
- 나머지 위젯은 기본값이다: replace_underscores, filter_tags, filter_subtags, filter_colors, filter_plurals 켬, auto_break 끔
- processed_text: `multiple views, dynamic pose, frame, silent comic, focus line, comic expression, sound effects, hcr_generator, fcomic_1to1000_pony, black pants`
- filtered_tags_list: `["grey pants"]`
- blacklist의 `comic` 과 `frame` 에 걸리는 fixed 태그는 모두 남는다. `hcr generator` 는 밑줄을 바꾼 fixed 태그 `hcr_generator` 와 같은 태그라 빠진다. `grey pants` 는 text에서 `black pants` 보다 앞이지만, 표기 맞추기에서 fixed 태그 `black pants` 가 앞으로 옮겨져 색만 다른 뒤 태그로 빠진다.
