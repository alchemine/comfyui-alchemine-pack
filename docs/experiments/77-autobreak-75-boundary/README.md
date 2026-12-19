# 77-autobreak-75-boundary

### 목적과 가설

- 목적: 실제 프롬프트에서 SDXLAutoBreak 가 75토큰에 들어가는 구간을 얼마나 나누는지, SDXLTokenAnalyzer 가 75토큰을 넘는 구간을 몇 개로 보이는지 잰다. 이슈 #77.
- 가설: 두 노드가 ComfyUI 가 돌려주는 첫 77토큰 덩어리만 세서, 딱 75토큰인 구간은 나뉘고 75를 넘는 구간은 75로 보인다.

### 방법

- 입력: ComfyUI `output/2026-12-20/` 의 jpg 1,094장에 저장된 워크플로에서, SDXLAutoBreak 출력을 보여 주는 ShowText 의 글을 꺼낸다. SDXLAutoBreak 가 넣은 `\n\nBREAK\n` 을 `,\n` 으로 되돌려 입력을 만들고, 같은 글은 한 번만 쓴다. 프롬프트는 공개하지 않으므로 `data/input/` 에만 둔다.
- 입력을 사용자가 적은 BREAK 로 나눈 구간마다, `VERSIONS` 에 적은 코드 버전(git ref 또는 작업 트리)의 SDXLAutoBreak 와 SDXLTokenAnalyzer 를 돌린다.
- 토큰은 ComfyUI 의 SDXL 토크나이저(`comfy.sdxl_clip.SDXLTokenizer`, 임베딩 폴더 포함)로 모든 덩어리를 센다.
- 실행: ComfyUI 루트에서 `.venv/bin/python custom_nodes/comfyui-alchemine-pack/docs/experiments/77-autobreak-75-boundary/scripts/compare.py`
- 결과: `data/output/result/${실행 시각}/result.json`

### 결과

| 지표 | main(수정 전) | 작업 트리(수정 후) |
|---|---|---|
| 입력 | 314개, 구간 628개 | 같음 |
| 75토큰을 넘는 구간 | 96개 | 같음 |
| 75토큰 이하인데 나뉜 구간 | 233개(모두 75토큰, 72+2 로 나뉜 것 228개) | 0개 |
| 75토큰을 넘는 조각 | 0개 | 0개 |
| 75토큰을 넘는 구간의 앞 조각 평균 | 73.18 | 73.99 |
| SDXLTokenAnalyzer 개수가 실제와 다른 구간 | 96개(모두 `75` 로 보임) | 0개 |

### 결론

- 가설대로다. 수정 전에 나뉜 233개는 모두 딱 75토큰이었고, 75를 넘는 96개는 모두 75로 보였다.
- 모든 덩어리를 세고 75를 넘을 때만 나누면 두 문제가 모두 0개가 되고, 75를 넘는 조각은 생기지 않는다.
