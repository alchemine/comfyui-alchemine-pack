# #74 Keep fixed tags as written when Process Tags replaces underscores

### 요약

- Process Tags 에서 replace_underscores 를 켜면 fixed_tags 에 든 태그의 밑줄이 공백으로 바뀌고, 그렇게 바뀐 fixed 태그가 blacklist 에 걸려 지워졌다. 색 거르기와 복수형 거르기는 fixed 태그도 지웠다.
- fixed 태그를 밑줄을 바꾼 모양으로 견주고 출력에서는 적힌 모양으로 돌려놓도록, 색과 복수형 거르기는 fixed 태그를 지우지 않도록 고쳤다.
- 사용자 입력 2건과 작가 트리거 4건 모두 출력이 입력과 글자까지 같아졌다(0/6 → 6/6).

### 이슈

1. fixed 태그의 밑줄이 공백으로 바뀐다.
   * ASIS: text 와 fixed_tags 에 `..., sound effects, hcr_generator, fcomic_1to1000_pony` 를 넣으면 출력에 `hcr generator` 가 나온다. 이 이름은 Danbooru 태그가 아니라 LoRA 트리거라서, 밑줄이 바뀌면 다른 낱말이 된다.
   * TOBE: fixed 태그는 `hcr_generator` 처럼 적힌 그대로 나온다.
2. blacklist 에 걸린 fixed 태그가 지워진다.
   * ASIS: blacklist_tags 에 `comic` 이 있으면 `fcomic_1to1000_pony` 가 출력에서 사라진다. replace_underscores 를 끄면 남는다. 작가 트리거 `nyalia_2025` 는 blacklist 의 `20` 에 걸려 사라진다.
   * TOBE: fixed 태그는 README 의 설명("필터링에 관계없이 보존할 태그")대로 blacklist 에 걸려도 남는다.
3. 색 거르기와 복수형 거르기가 fixed 태그를 지운다.
   * ASIS: fixed_tags 에 `black pants, grey pants, red pants` 를 넣어도 `black pants` 만 남는다. fixed_tags 에 `frame, frames` 를 넣어도 `frame` 만 남는다.
   * TOBE: fixed 태그는 모두 남는다. fixed 태그 뒤에 오는 fixed 가 아닌 태그는 지금처럼 지운다.

### 원인

1. Process Tags 는 밑줄 바꾸기를 텍스트 전체에 하므로 fixed 태그의 밑줄도 바뀐다.
2. FilterTags 와 FilterSubtags 는 fixed_tags 에 든 태그를 보호하는데, fixed_tags 에는 밑줄이 남아 있고 견줄 텍스트는 밑줄이 바뀐 뒤라서, 밑줄이 든 fixed 태그는 fixed 로 인정받지 못한다.
3. 보호를 잃은 fixed 태그는 blacklist 검사를 받는다. blacklist 의 항목은 부분 문자열로 찾으므로, `comic` 이 `fcomic 1to1000 pony` 에, `20` 이 `nyalia 2025` 에 걸린다.
4. FilterColors 와 FilterPlurals 는 fixed_tags 를 받지 않아, 앞의 태그와 색이나 s 만 다르면 fixed 태그여도 지운다.

### 솔루션

1. fixed_tags 도 밑줄을 바꾼 모양으로 견주고, 다 거른 뒤 출력에서는 fixed 태그를 적힌 모양으로 돌려놓는다.
   - `ProcessTags.execute` 가 `replace_underscores` 일 때 fixed_tags 에도 밑줄 바꾸기를 하고, 바뀐 모양에서 적힌 모양으로 가는 표를 만든다.
   - 모든 단계가 끝난 텍스트를 `BREAK` 와 쉼표로 나눠, 표에 있는 태그만 적힌 모양으로 바꾼다. 가중치와 괄호는 fixed_tags 를 정리한 모양 그대로 남는다.
   - 견주는 모양은 이전과 같아서, 다른 태그가 fixed 태그에 묻히는지(예: `generator`), fixed 가 아닌 태그의 밑줄과 blacklist 는 이전과 같다.
   - 다른 태그가 fixed 태그의 밑줄만 바꾼 모양이면(예: `hcr generator`) 중복으로 합쳐지고 적힌 모양으로 남는다.
2. 색 거르기와 복수형 거르기는 fixed 태그를 지우지 않는다.
   - `FilterColors.execute` 와 `FilterPlurals.execute` 가 `fixed_tags` 를 받는다. Process Tags 가 밑줄을 바꾼 fixed_tags 를 넘긴다. 두 노드의 위젯은 그대로다.
   - fixed 태그도 앞 태그로 센다. 그래서 fixed `black pants` 뒤의 fixed 가 아닌 `grey pants` 는 지금처럼 지운다.
3. README.md 와 README_ko.md 의 `replace_underscores`, `fixed_tags` 설명에 fixed 태그는 적힌 모양으로 남는다고 적는다.

### 검증

#### 대표 시나리오

text 와 fixed_tags 에 같은 입력을 넣고, blacklist_tags 는 `comic, koma, frame, 20`, 나머지 위젯은 기본값으로 돌린 출력이다.

| 입력 | Before | After |
|---|---|---|
| `..., comic, speech bubble, ..., hcr_generator, fcomic_1to1000_pony` (사용자 보고) | `..., sound effects, hcr generator` | `..., sound effects, hcr_generator, fcomic_1to1000_pony` |
| `..., silent comic, ..., hcr_generator, fcomic_1to1000_pony` | `..., sound effects, hcr generator` | `..., sound effects, hcr_generator, fcomic_1to1000_pony` |
| `nyalia_2025` | (빈 출력) | `nyalia_2025` |
| `xi410_type1` | `xi410 type1` | `xi410_type1` |
| `yukihotaru_type1` | `yukihotaru type1` | `yukihotaru_type1` |
| `lucifel99_type1` | `lucifel99 type1` | `lucifel99_type1` |
| `on one knee, black pants, sneakers, grey pants, red pants, black coat, black shirt` (blacklist 없음) | `on one knee, black pants, sneakers, black coat, black shirt` | 입력 그대로 |
| `frame, frames` (blacklist 없음) | `frame` | `frame, frames` |

#### 전체 테스트

테스트: [tests/issue/74-keep-fixed-tags-as-written-when-process-tags-replaces-underscores/](../../../tests/issue/74-keep-fixed-tags-as-written-when-process-tags-replaces-underscores/)

| 검증 내용 | 개선점 | Before | After |
|---|---|---|---|
| text 와 fixed_tags 에 같은 프롬프트를 넣고 기본 위젯으로 돌리면 출력이 입력과 글자까지 같다 (대표 6건) | fixed 태그의 밑줄과 blacklist 탈락 | 0/6 | 6/6 |
| fixed 태그가 적힌 대로 남는다: 기준, 맨 앞, 가중치, 괄호, BREAK 옆, 작가 트리거 2개 (7건) | 밑줄과 blacklist 탈락 | 0/7 | 7/7 |
| 다른 태그가 fixed 태그의 밑줄만 바꾼 모양이면 하나로 합쳐 적힌 모양으로 남는다 | 같은 태그의 두 모양 | 실패 | 통과 |
| filter_tags 를 꺼도 fixed 태그는 적힌 대로다 | 밑줄 | 실패 | 통과 |
| fixed 태그에 묻히는 태그는 지워진다 | 바뀌지 않아야 함 | 실패 (기준 입력의 밑줄 때문) | 통과 |
| fixed 가 아닌 태그는 밑줄이 바뀐다 | 바뀌지 않아야 함 | 실패 (기준 입력의 밑줄 때문) | 통과 |
| fixed 가 아닌 태그는 blacklist 로 지워진다 | 바뀌지 않아야 함 | 실패 (기준 입력의 밑줄 때문) | 통과 |
| replace_underscores 를 끄면 아무것도 바뀌지 않는다 | 바뀌지 않아야 함 | 통과 | 통과 |
| fixed 태그가 없으면 이전과 같다 | 바뀌지 않아야 함 | 통과 | 통과 |
| 색 거르기와 복수형 거르기가 fixed 태그를 남긴다: 색이 다른 옷, 가중치, 밑줄, BREAK 너머, s 만 다른 두 태그 (5건) | 색과 복수형 탈락 | 0/5 | 5/5 |
| fixed 태그 뒤의 fixed 가 아닌 태그는 지워진다 (색, 복수형) | 바뀌지 않아야 함 | 2/2 | 2/2 |
| fixed 태그가 없으면 이전과 같다 (색, 복수형) | 바뀌지 않아야 함 | 2/2 | 2/2 |
| filter_colors 를 끄면 거르지 않는다 | 바뀌지 않아야 함 | 통과 | 통과 |

### 결과

- 대표 시나리오: 6건 중 0건(0%) → 6건(100%) 통과
- 시나리오: 24건 중 7건(29%) → 24건(100%) 통과
- 리포 전체 테스트: 288건 통과 (기존 테스트 포함, 실패 0건)

### 고찰

1. fixed 태그가 Danbooru 표기(`blue_eyes`)로 적혀 있어도 이제 밑줄을 바꾸지 않는다. fixed 태그는 적힌 대로 두는 것이 README 의 설명이고, 밑줄이 이름의 일부인 트리거와 Danbooru 표기를 글자만으로 구별할 수 없어서다. 공백으로 바꾸려면 fixed_tags 앞에 ReplaceUnderscores 를 둔다.
2. FilterColors 와 FilterPlurals 노드 자체에는 fixed_tags 위젯을 두지 않았다. 노드를 따로 쓸 때 fixed 태그를 지키려면 위젯이 필요하지만, 노드 구성이 바뀌는 일이라 이번 범위에 넣지 않았다.

### 참고

- 이슈: https://github.com/alchemine/comfyui-alchemine-pack/issues/74
- 같은 원인의 TagsGenerator 이슈: https://github.com/alchemine/comfyui-generator-pack/issues/105
