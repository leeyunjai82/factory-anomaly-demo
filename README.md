# Factory Anomaly Inspection Demo

RealSense D405 + [anomalib](https://github.com/open-edge-platform/anomalib) (PatchCore) 기반의
비지도(정상품만 학습) 공장 부품 이상탐지 시연 웹앱. FastAPI 웹 HMI에서 샘플 수집·학습·보정을
수행하고, 모델은 OpenVINO로 변환해 엣지에서 실시간 추론한다. 조명·반사에 강한 depth(깊이)
입력 모드를 지원한다.

구성 파일은 단 두 개다: `main.py`(서버·카메라·검출·학습 통합) + `index.html`(UI).

## 요구사항

- Python 3.10+ (권장)
- (선택) Intel RealSense D405 — 없으면 합성 MOCK 영상으로 동작
- (선택) 실제 학습/추론용 anomalib · torch · openvino — 없으면 MOCK 모드로 동작

## 설치

```bash
# 가상환경 생성
python -m venv anomalib_env
# Windows:  anomalib_env\Scripts\activate
# Linux/Mac: source anomalib_env/bin/activate

# 최소 실행 의존성
pip install -r requirements.txt
```

`requirements.txt`의 필수 항목만 설치하면 앱은 바로 뜨지만, 실제 탐지를 하려면
파일 안에 주석 처리된 선택 항목(anomalib[openvino], torch, openvino, pyrealsense2)의
주석을 풀어 함께 설치한다.

```bash
# 실제 탐지까지 하려면 (예)
pip install "anomalib[openvino]" torch torchvision openvino pyrealsense2
anomalib install   # anomalib 하위 의존성 설치
```

## 실행

```bash
python main.py                 # 기본 CPU 추론
python main.py --device GPU    # 내장/외장 GPU 추론
python main.py --device NPU    # NPU 추론 (지원 시)
python main.py --port 8000
```

브라우저에서 `http://localhost:8000` 접속.

- `dataset/`, `models/` 폴더는 실행 중 자동 생성된다(캡처 이미지·학습 모델 저장).

## 사용 순서

1. **INSPECT AREA(ROI)** 슬라이더로 검사 영역을 부품에 맞춘다.
2. 정상품을 비추고 **BURST 30** 으로 정상 샘플 50~100장 수집.
3. **TRAIN + APPLY** 로 학습·적용(정상 화면을 약 6초 유지 → 정상 기준 자동 보정).
4. 결함/이물을 보이고 **SET DEFECT**, 정상 상태에서 **SET NORMAL** 로 기준 보정.
5. 이후 정상=PASS, 결함=FAIL 로 판정.

## 주요 기능

- **SENSE MODE (DEPTH / RGB)** : DEPTH는 조명·반사에 강함. 근/원거리(mm) 슬라이더로 범위 조정.
- **HEATMAP** : 이상 영역 오버레이(표시용, 판정에는 영향 없음). 기본 OFF.
- **SIGNAL MONITOR** : 이상 점수 추이 파형(정상품 점수 분포 확인용).
- **SAVE / LOAD MODEL** : 학습된 모델(zip) 저장·재적용.

## 참고

- 표시되는 점수 %는 확률이 아니라 "정상 기준으로부터의 이탈 정도"의 상대값이다
  (0% 정상 기준, 50% 합·불 경계, 100% 결함 기준).
- PatchCore는 부품 위치·각도에 민감하므로, 지그 고정 등으로 부품을 일정한
  자세로 제시할수록 판정이 안정적이다.

## 파일 구조

```
main.py           # FastAPI 서버 + 카메라 + 검출 + 학습(전부 통합)
index.html        # 웹 HMI
requirements.txt  # 의존성 (필수 + 선택)
```
