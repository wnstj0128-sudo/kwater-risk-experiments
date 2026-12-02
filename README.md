# K-water 현장 위험 분류 실험

이미지에서 특징을 추출해 위험 유형 분류기를 훈련하는 실험 코드입니다.

- `make_split.py`는 학습 데이터의 분할을 생성합니다.
- `extract_features.py`는 이미지에서 Qwen3-VL 시각 특징을 추출합니다.
- `train_head.py`는 추출한 특징으로 보조 분류기를 훈련합니다.
- `vision_head.py`와 `visual_features.py`는 보조 분류기의 추론 코드를 제공합니다.

허가받은 학습 데이터와 기반 모델이 있는 환경에서 위 순서대로 실행하세요. 기본 입력 위치는 사용자 홈의 `Kwater` 폴더입니다. `KWATER_INPUT_DIR`로 입력 루트를 바꾸거나, `KWATER_TRAIN_DIR`과 `KWATER_MODEL_DIR`로 학습 데이터와 모델의 위치를 각각 지정할 수 있습니다. 데이터, 기반 모델, 가중치, 대회 제공 소스와 제출 ZIP은 이 저장소에 포함되어 있지 않습니다.
