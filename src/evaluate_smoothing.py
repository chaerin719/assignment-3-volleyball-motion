"""배구 영상에서 중앙값 필터의 효과와 부작용을 비교한다."""

from pathlib import Path
import json

from matplotlib.figure import Figure
import numpy as np

from compare_height import trim_to_ground


ROOT = Path(__file__).resolve().parents[1]


def median_filter(motion, width):
    # 현재 프레임 주변의 좌표별 중앙값을 사용해 짧게 튀는 값을 줄인다.
    radius = width // 2
    padded = np.pad(motion, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)
    return np.median(windows, axis=-1)


def signals(motion):
    hip = motion[:, [23, 24]].mean(axis=1)
    wrist = motion[:, 16] - hip
    ankle_step = np.linalg.norm(np.diff(motion[:, 28], axis=0), axis=1)
    return ankle_step, wrist[:, 1]


def measure(ankle_step, wrist_height):
    # 프레임 19의 급변이 주변 프레임으로 옮겨갔는지도 확인한다.
    nearby_jump = ankle_step[14:24].max()
    swing_peak = 66 + int(np.argmax(wrist_height[66:85]))
    return {
        "ankle_max_cm": float(nearby_jump * 100),
        "wrist_peak_cm": float(wrist_height[swing_peak] * 100),
        "wrist_peak_frame": swing_peak,
    }


def main():
    with np.load(ROOT / "output/volleyball_raw.npz") as archive:
        raw = archive["data"][:, 2:5].reshape(-1, 33, 3)
        fps = float(archive["fps"])

    median3 = median_filter(raw, 3)
    median5_corrected = trim_to_ground(median_filter(raw, 5))
    swapped = raw.copy()
    # 원본 영상에서 좌우 발목 표시가 뒤바뀐 19번 프레임(0부터 계산)만 수정한다.
    swapped[19, [27, 28]] = raw[19, [28, 27]]
    swap_corrected = trim_to_ground(swapped)
    results = {
        "Raw": raw,
        "Height": trim_to_ground(raw),
        "Median 3": median3,
        "Median 3 + height": trim_to_ground(median3),
        "Median 5 + height": median5_corrected,
        "Median 7 + height": trim_to_ground(median_filter(raw, 7)),
        "Ankle swap + height": swap_corrected,
    }
    figure = Figure(figsize=(10, 3.5), layout="constrained")
    ankle_axis, wrist_axis = figure.subplots(1, 2)
    time = np.arange(len(raw)) / fps
    metrics = {}
    for label, motion in results.items():
        ankle_step, wrist_height = signals(motion)
        metrics[label] = measure(ankle_step, wrist_height)
        if label in ("Height", "Median 3 + height", "Median 5 + height", "Median 7 + height"):
            ankle_axis.plot(time[1:], ankle_step * 100, label=label)
            wrist_axis.plot(time, wrist_height * 100, label=label)
    ankle_axis.set(title="Right ankle: frame-to-frame movement", xlim=(0.43, 0.87))
    wrist_axis.set(title="Swing: wrist height relative to hips", xlim=(2.2, 2.8))
    for axis in (ankle_axis, wrist_axis):
        axis.set(xlabel="Time (s)", ylabel="Distance (cm)")
        axis.grid(alpha=0.2)
    wrist_axis.legend(fontsize=8)
    figure.savefig(ROOT / "visualization/volleyball_smoothing.png", dpi=170)
    serialized = json.dumps(metrics, indent=2)
    (ROOT / "output/volleyball_smoothing_metrics.json").write_text(serialized + "\n", encoding="utf-8")
    np.save(ROOT / "output/volleyball_median5_height_corrected.npy", median5_corrected)
    print(serialized)


if __name__ == "__main__":
    main()
