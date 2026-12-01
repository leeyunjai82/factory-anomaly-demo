# Factory Anomaly Inspection Demo

RealSense D405 + [anomalib](https://github.com/open-edge-platform/anomalib) 기반 2단계 불량 검사 웹앱.
FastAPI 웹 HMI에서 **데이터 수집 → 학습 → 시험(성능지표 리포트)** 까지 수행하고, 모델은 OpenVINO로
변환해 엣지(CPU/GPU/NPU)에서 추론한다.

| 단계 | 모델 | 학습 데이터 | 출력 |
|---|---|---|---|
| 1단계 | PatchCore (anomalib) | 정상품만 | 이상 점수·히트맵 → PASS / FAIL |
| 2단계 | ResNet18 분류기 (히트맵 고점 크롭) | 불량 유형별 샘플 | 불량 유형 (FAIL일 때만) |

## 파일

```
main.py        웹 서버 · 카메라 · 실시간 검사 루프
pipeline.py    1/2단계 학습 · 추론 · 시험 평가 · 리포트 (CLI 겸용)
jig_align.py   ArUco 4마커 지그 정렬 (마커 출력 · 셀프테스트 포함)
index.html     웹 UI
```

## 설치

```bash
python -m venv anomalib_env
source anomalib_env/bin/activate        # Windows: anomalib_env\Scripts\activate
pip install -r requirements.txt
pip install "anomalib[openvino]==2.7.1" torch torchvision openvino   # 실제 학습/추론
pip install pyrealsense2                                              # D405 사용 시
```

검증 조합: anomalib 2.7.1 / torch 2.15.0+cpu / torchvision 0.29.2 / openvino 2026.4.1.
anomalib이 없으면 **MOCK 모드**(가짜 점수)로 뜨고, 화면 상단에 빨간 경고가 표시되며 학습·시험이 막힌다.
첫 학습 시 wide_resnet50_2 / resnet18 사전학습 가중치를 내려받고, 웹 UI는 Pretendard 웹폰트(jsdelivr)를 불러오므로 인터넷 연결을 전제로 한다(오프라인이면 시스템 글꼴로 대체).

## 실행

```bash
python main.py                 # CPU
python main.py --device GPU    # 내장/외장 GPU
python main.py --device NPU    # NPU (지원 시)
```

브라우저에서 `http://localhost:8000`.

## 사용 순서

1. **(선택) 지그 정렬** — `python jig_align.py make --marker-mm 20 --dpi 600` 으로 마커를 출력해 지그 4모서리에
   부착하고, SETTINGS에서 정렬 ON + 지그 치수 입력. 마커가 안 보이면 `NO JIG` 로 검사를 건너뛴다.
2. **① 정상품 수집** — 부품을 바꾸거나 다시 놓을 때마다 BURST 30. 권장 150~300장.
   버스트 단위로 hold-out이 분리되므로 한 부품만 연속 촬영하면 보정이 낙관적으로 나온다.
3. **① 불량 샘플 수집** — 유형 선택 후 CAPTURE. 유형별 3장 이상(권장 10장+).
4. **② TRAIN ALL** — 1단계 학습 → hold-out 정상 + 불량 샘플로 임계값 자동 결정 → 2단계 분류기 학습.
   임계값만 다시 정하려면 RE-CAL.
5. **③ 시험** — 시험 시료를 라벨(good / 유형) 지정해 수집하거나, zip(`good/`, `<유형>/` 폴더) 업로드 → RUN TEST.
   시험 시료는 학습에 쓰이지 않는다.
6. 리포트(HTML/JSON/CSV)를 REPORT / ZIP 버튼으로 받는다. `reports/` 에도 저장된다.

## 시험 리포트 항목

- 1단계: TP/FN/FP/TN, Precision, Recall, F1, Accuracy, 미탐율(FNR), 과검율(FPR), AUROC, Recall 95% 신뢰구간(Wilson)
- 불량 유형별 검출율, 2단계 유형 정확도·Macro-F1·혼동행렬
- 처리 시간 평균/표준편차/P95/최대 (ms), 장치
- KPI 판정: SETTINGS의 지표(기본 Recall)·목표(기본 80%) 대비 달성/미달, 시료 수·유형 수 미달 경고
- 판정 임계값은 학습 단계에서 결정되며 시험셋으로 조정하지 않는다
  (시험셋 기준 사후 최적값은 참고용으로만 표시).

## CLI (UI 없이 동일 파이프라인)

```bash
python pipeline.py train1 --view 0
python pipeline.py train2 --view 0
python pipeline.py recal  --view 0
python pipeline.py eval   --view 0 --dir path/to/testset
```

## 데이터 구조

```
dataset/view0/train/good/        정상 (1단계 학습 + hold-out)
dataset/view0/defect/<유형>/      불량 샘플 (임계값 + 2단계 학습)
dataset/view0/eval/<good|유형>/   시험 시료 (캡처)
dataset/view0/eval_ext/<이름>/    시험 시료 (zip 업로드)
models/view0/                    model.xml/bin, calib.json, cls.xml/bin, cls.json
reports/view0_<시각>/             report.html, report.json, results.csv
settings.json                    UI 설정 (해상도, coreset, 유형, 정렬, KPI)
```

## 참고

- 점수 %는 확률이 아니다. 0% = 정상 기준, 50% = 자동 임계값, 100% = 임계값의 2배 이탈.
- 해상도(`image_size`)를 올리면 작은 결함 검출에 유리하지만 PatchCore 메모리뱅크가 커진다
  (모델 zip 크기·RAM 증가). 해상도·coreset·유형을 바꾸면 재학습이 필요하다.
- PatchCore는 위치를 비교하지 않으므로 조립 위치 틀어짐 같은 위치성 불량은 별도 규칙 검사가 필요하다.
- DEPTH 모드에서 정렬은 컬러 영상의 마커로 계산해 depth 영상에 적용한다(RealSense align 기준).
