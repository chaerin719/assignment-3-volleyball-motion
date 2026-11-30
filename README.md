# Assignment 3 · 3D Motion Data Post-Processing

배구 영상에서 3D 관절 좌표를 추출하고, 발끝 높이 보정과 중앙값 스무딩의 효과를 비교한 과제입니다. BlazePose의 추출 설정과 발끝 높이 보정은 수업에서 제공된 예제를 따랐습니다.

## 실행 방법

Python 3.11이 필요합니다. 분석에 사용한 배구 영상은 로컬에서 `input/volleyball.mp4`로 준비합니다. MP4 비교 영상까지 생성하려면 FFmpeg가 PATH에 등록되어 있어야 합니다.

```powershell
python -m pip install -r requirements.txt
python src/extract_pose.py input/volleyball.mp4 output/volleyball_raw.npz
python src/inspect_pose.py output/volleyball_raw.npz visualization/volleyball_raw_joints.png
python src/compare_height.py output/volleyball_raw.npz output visualization/volleyball_height_comparison.png
python src/evaluate_smoothing.py
python src/visualize_motion.py
```

## 실험 결과

| 방법 | 오른쪽 발목 최대 이동량 | 골반 기준 오른쪽 손목 최고점 |
| --- | ---: | ---: |
| 원본 | 38.5 cm | 97.2 cm |
| 발끝 높이 보정 | 40.7 cm | 97.2 cm |
| 중앙값 3프레임 | 27.7 cm | 94.4 cm |
| 중앙값 3프레임 후 높이 보정 | 28.2 cm | 94.4 cm |
| 중앙값 5프레임 후 높이 보정 | 19.3 cm | 93.9 cm |
| 중앙값 7프레임 후 높이 보정 | 15.7 cm | 89.2 cm |
| 19번 프레임 좌우 발목 교환 후 높이 보정 | 26.6 cm | 97.2 cm |

발목은 0.63초 주변의 프레임 간 최대 3D 이동량을, 손목은 스윙 구간의 최고 높이를 비교했습니다. 분석한 영상에서는 발목 급변과 손목 최고점 손실을 함께 고려해 5프레임을 선택했습니다. 결과는 `output/volleyball_smoothing_metrics.json`에 저장됩니다.

직접 교환 실험에서는 영상에서 확인한 19번 프레임의 왼쪽·오른쪽 발목 좌표만 바꾸고 같은 높이 보정을 적용했습니다. 발목 최대 이동량은 40.7cm에서 26.6cm로 줄었고, 손목 최고점과 시점은 유지됐습니다. 이 실험에서는 확인된 프레임을 수동으로 지정했습니다.
