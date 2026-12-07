# 하이봇 (Hibot) · 손끝을 따라 비추는 작업 조명 로봇팔

> 카메라 2대로 사용자의 검지 끝을 실시간으로 추적해 작업 지점을 비추고, "하이봇" 음성 호출로 조작하는 로봇팔 조명

**제21회 한국로봇종합학술대회(KRoC 2026) RED Show 우수상** · 2025.10 ~ 2026.02 · 5인 팀

<p align="center">
  <img src="assets/hibot.jpg" width="59%" alt="손 추적 화면과 리더암을 이용한 데이터 수집">
  <img src="assets/redshow.jpg" width="33%" alt="RED Show 현장 전시">
</p>
<p align="center"><sub>왼쪽: 손 추적 화면과 리더암으로 조명 자세를 잡는 데이터 수집 · 오른쪽: RED Show 현장 전시</sub></p>

| 항목 | 내용 |
|---|---|
| 결과 | 시연 당일 20회 시도, 손 추적·음성 명령을 포함한 **전체 시나리오 성공률 95%** |
| 핵심 모델 | 검지 끝 픽셀 좌표 4개 → 관절 각도 5개, **파라미터 1,597개** 소형 MLP |
| 내 담당 | 손 좌표 → 관절 각도 모델(설계·학습, PyTorch) · 시연 현장 대응 |

---

## 시스템 구성

```mermaid
flowchart LR
    subgraph 인식
        C1[왼쪽 카메라] --> MP[MediaPipe Hands<br/>검지 끝 픽셀 좌표]
        C2[오른쪽 카메라] --> MP
        MIC[USB 마이크]
    end
    subgraph 판단["판단 · Jetson Orin Nano"]
        MP -->|x, y × 2| MLP[소형 MLP<br/>4 → 5]
        MIC --> STT[Google Speech API] --> FZ[호출어 퍼지 매칭<br/>명령어 매칭]
    end
    subgraph 구동
        MLP -->|관절 각도 5개| ARM[5축 로봇팔<br/>DYNAMIXEL SDK]
        FZ -->|밝기 · 색 · 추적 모드| ARD[Arduino<br/>LED 조명]
    end
```

| 구분 | 구성 |
|---|---|
| 카메라 | USB 카메라 2대 (좌·우), MediaPipe Hands로 검지 끝(landmark 8) 추출 |
| 연산 | NVIDIA Jetson Orin Nano |
| 로봇팔 | 팔로워 XL430-W250-T ×3 + XL330-M288-T ×2, 리더암 XL330 계열 (데이터 수집용) |
| 조명 | Arduino + LED, 시리얼 명령으로 밝기·색 제어 |
| 음성 | USB 마이크 + Google Cloud Speech-to-Text |

<p align="center">
  <img src="assets/lamp_front.jpg" width="45%" alt="정면: 프레임 양쪽 카메라와 조명 로봇팔">
  <img src="assets/lamp_side.jpg" width="45%" alt="측면: 리더암으로 조명 자세 잡기">
</p>
<p align="center"><sub>알루미늄 프레임 양 끝의 카메라 2대가 손을 보고, 가운데 로봇팔 끝의 조명이 손끝을 비춥니다. 오른쪽 주황색 팔이 데이터 수집용 리더암입니다.</sub></p>

<p align="center">
  <img src="assets/two_cameras.jpg" width="90%" alt="두 카메라에서 본 검지 끝 추적">
</p>
<p align="center"><sub>좌·우 카메라가 각각 잡은 검지 끝 픽셀 좌표. 이 4개 값이 모델의 입력입니다.</sub></p>

---

## 손 좌표 → 관절 각도 모델 (담당)

### 입력과 출력

| | 내용 |
|---|---|
| 입력 (4) | `cam_left_x, cam_left_y, cam_right_x, cam_right_y` — 두 카메라의 검지 끝 픽셀 좌표 |
| 출력 (5) | `follower_pos6 ~ pos10` — 로봇팔 관절 5개 목표 위치 |

### 데이터

리더암으로 조명을 원하는 위치·각도에 맞춰 두고, 그때의 검지 좌표와 팔로워 관절 값을 한 줄씩 기록했습니다(`unified_logger.py`, snapshot 모드). 사람이 "이 손 위치라면 조명은 여기서 이렇게 비춰야 한다"를 직접 보여 주는 방식입니다.

### 모델과 학습

```
Linear(4→8) → LayerNorm → ReLU
Linear(8→16) → LayerNorm → ReLU
Linear(16→32) → LayerNorm → ReLU
Linear(32→16) → LayerNorm → ReLU
Linear(16→8) → LayerNorm → ReLU
Linear(8→5)
```

- 은닉 5층 MLP (8 → 16 → 32 → 16 → 8), **총 1,597개 파라미터**
- 입력·출력 모두 `StandardScaler`로 표준화, 스케일러를 체크포인트에 함께 저장해 추론 때 같은 변환과 역변환 적용
- 손실 MSE, 옵티마이저 AdamW
- 은닉층 1개에서 시작해 층 수와 크기를 바꿔 가며 실험했고, 적은 데이터에서 과적합을 막고 Jetson에서 추론 지연을 줄이도록 작게 유지

모델 구조 변천 (저장된 체크포인트의 가중치 형태 기준)

| 시기 | 구조 | 출력 |
|---|---|---|
| 2025.09 | 4 → 12 → 4 (은닉 1층) | 관절 4개 |
| 2025.09 | 4 → 8 → 16 → 8 → 4 | 관절 4개 |
| 2025.11 | 4 → 8 → 16 → 8 → 5 | 관절 5개 (5축 전환) |
| 2025.11 ~ 2026.01 | **4 → 8 → 16 → 32 → 16 → 8 → 5** | 관절 5개 (최종) |

같은 시기에 XGBoost, 스킵 연결을 넣은 MLP, 한쪽 카메라 좌표가 빠져도 받을 수 있는 NaN 마스크 입력 MLP도 비교해 봤습니다(`train_set/`).

### IK 대신 학습 매핑을 택한 이유와 그 대가

- **처음엔 기하 IK로 구현했습니다.** 하지만 조명은 손끝에 닿는 게 아니라 떨어진 곳에서 비춰야 해서 어느 각도로 비출지를 수식으로 정하기 어려웠고, 손이 조금만 움직여도 IK 해가 튀거나 관절 한계를 넘었습니다. IK에 목표를 넣으려면 각 카메라의 내부 파라미터, 카메라 간 외부 파라미터, 카메라-로봇 변환도 모두 구해야 했습니다.
- **그래서 두 카메라 사이 캘리브레이션 없이** 각 카메라의 픽셀 좌표를 그대로 넣고, 리더암으로 잡은 조명 자세를 따라 하도록 학습시켰습니다. 두 카메라의 위치 관계와 카메라-로봇 관계도 모델이 데이터에서 함께 배웁니다.
- **대가:** 카메라가 조금만 움직여도 모델 안에 묻힌 관계가 틀어져, 데이터를 다시 모아 재학습해야 했습니다. 이후 [street-real2sim](https://github.com/kbgkbg/street-real2sim)에서는 센서 간 시간차와 카메라-라이다 외부 파라미터를 직접 추정해, 센서 배치를 판단 로직과 분리했습니다.

---

## 실행 구조

메인 실행 파일 `concurrent_voice_hardware_runner_gil.py`는 무거운 작업과 기다리는 작업을 나눠 돌립니다.

| 작업 | 실행 방식 | 이유 |
|---|---|---|
| MediaPipe 손 추적 | 카메라마다 별도 프로세스 (`spawn`) | 무거운 연산이라 같은 프로세스에 두면 Python GIL 때문에 제어 루프가 밀림 |
| 프로세스 간 큐 | 크기 2, 가득 차면 오래된 값 버림 | 지연이 쌓이지 않게 항상 최신 좌표만 처리 |
| 음성 인식 · Arduino 통신 | 스레드 | 대부분 I/O 대기라 스레드로 충분 |
| 모델 추론 · 모터 명령 | 메인 루프 | 좌표를 받아 관절 목표를 계산하고 전송 |

안전 장치

- 관절별 안전 범위(`safe_zone`)로 목표 위치 클램핑
- 손 좌표: 4 px 미만 움직임은 떨림으로 보고 무시, 60 px 넘게 움직이면 즉시 반영
- 출력 관절 값에 EMA(α = 0.1)를 걸어 조명이 튀지 않게 이동
- 손을 놓쳐 입력이 비면 모델을 돌리지 않고 마지막 정상 위치 유지
- 모터 통신 연속 10회 실패 시 비상 정지
- 카메라 읽기 실패 시 자동 재연결, Arduino 자동 재연결

---

## 시연 현장 대응 (담당)

| 단계 | 내용 |
|---|---|
| 문제 | 실험실에서는 안정적이던 손 추적이 시연장에서 끊기고, 전시장 소음에 음성 호출도 자주 실패 |
| 원인 | 로그를 보니 관람객 수와 조명 변화가 손 인식을, 주변 소음과 오인식이 호출어 인식을 흔들고 있었음 |
| 개선 | 손 검출 기준값을 현장 인파·조명에 맞춰 직접 조정 · 마이크에 종이 원뿔을 씌워 정면 소리만 받음 · 호출어 '하이봇'은 인식 결과와 편집 거리(Levenshtein) 1 이내면 인정하는 퍼지 매칭으로 오인식 흡수(자주 틀리는 변형어도 목록으로 등록) |
| 결과 | 시연 당일 20회 시도, 전체 시나리오 성공률 **95%** · 우수상 |

```python
# concurrent_voice_hardware_runner_gil.py
WAKE_CANONICAL = "하이봇"

def is_wake_word(text: str) -> bool:
    if fuzzy_match_word(text, WAKE_CANONICAL, 1):   # 편집 거리 1 이내 허용
        return True
    ...
```

---

## 주요 파일

```
hibot/
├── concurrent_voice_hardware_runner_gil.py  # 최종 통합 실행 파일 (손 추적 + 모델 + 음성 + 조명)
├── feedforward_camera_joint.py              # 좌표 → 관절 MLP 학습
├── unified_logger.py                        # 리더암 + 손 좌표 데이터 수집
├── leader_follower_sync.py                  # 리더-팔로워 동기화
├── voice_recognition_improved.py            # 음성 인식
├── controllers/                             # Arduino · 음성 · 로봇 제어
├── firmware/                                # Arduino LED 펌웨어 (PlatformIO)
├── unified_log_*.csv                        # 수집 데이터
└── feedforward_camera_joint_*.pth           # 학습된 체크포인트
```

## 실행

```bash
# 모델 학습
python feedforward_camera_joint.py --data unified_log_20260116_130708.csv \
  --hidden-sizes 8,16,32,16,8

# 시연 실행 (Jetson Orin Nano)
export GOOGLE_APPLICATION_CREDENTIALS=<서비스 계정 키 경로>
python concurrent_voice_hardware_runner_gil.py \
  --model feedforward_camera_joint_20260116_133712.pth --display
```

## 기술 스택

`Python` `PyTorch` `MediaPipe Hands` `OpenCV` `DYNAMIXEL SDK` `Arduino (PlatformIO)` `Google Cloud Speech-to-Text` `Jetson Orin Nano`
