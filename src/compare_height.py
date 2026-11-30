"""교수님 예제의 높이 보정을 적용하고 원본과 비교한다."""

import argparse
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np


def trim_to_ground(raw):
    # 교수님 예제 p1_2_post_processing.py의 높이 보정과 동일하다.
    # 매 프레임에서 낮은 쪽 발끝을 높이 0으로 옮기고, 지면 아래의 좌표를 0으로 제한한다.
    corrected = raw.copy()
    corrected[:, :, 1] -= np.min(raw[:, [31, 32], 1], axis=1, keepdims=True)
    corrected[:, :, 1] = np.maximum(corrected[:, :, 1], 0)
    return corrected


def plot_comparison(raw, corrected, fps, figure_path):
    time = np.arange(len(raw)) / fps
    figure = Figure(figsize=(11, 7), layout="constrained")
    axes = figure.subplots(2, 2)
    for seq, label in ((raw, "Raw"), (corrected, "Height corrected")):
        foot = np.min(seq[:, [31, 32], 1], axis=1)
        hip = np.mean(seq[:, [23, 24]], axis=1)
        ankle_step = np.linalg.norm(np.diff(seq[:, 28], axis=0), axis=1)
        wrist = (seq[:, 16] - hip)[:, 1]
        axes[0, 0].plot(time, foot, label=label)
        axes[0, 1].plot(time, hip[:, 1], label=label)
        axes[1, 0].plot(time[1:], ankle_step, label=label)
        axes[1, 1].plot(time, wrist, label=label, linestyle="--" if label != "Raw" else "-")
    axes[0, 0].axhline(0, color="gray", linewidth=0.8)
    axes[1, 0].axvline(19 / fps, color="gray", linestyle=":")
    axes[1, 1].axvline(76 / fps, color="gray", linestyle=":")
    for axis, title in zip(axes.flat, ("Lowest toe height", "Hip midpoint height",
                                       "Right ankle step per frame", "Right wrist height relative to hips")):
        axis.set(title=title, xlabel="Time (s)", ylabel="Distance (m)")
        axis.legend()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keypoints", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()

    with np.load(args.keypoints) as archive:
        data = archive["data"]
        fps = float(archive["fps"])
        frames = int(archive["frame_count"])
    expected = np.indices((frames, 33)).reshape(2, -1).T
    if not np.array_equal(data[:, :2], expected):
        raise SystemExit("연속 프레임마다 33개 관절이 있어야 합니다.")
    raw = data[:, 2:5].reshape(frames, 33, 3)
    corrected = trim_to_ground(raw)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "volleyball_height_corrected.npy", corrected)
    plot_comparison(raw, corrected, fps, args.figure)

    for seq, label in ((raw, "Raw"), (corrected, "Height corrected")):
        foot = np.min(seq[:, [31, 32], 1], axis=1)
        step = np.linalg.norm(seq[19, [27, 28]] - seq[18, [27, 28]], axis=1)
        hip = np.mean(seq[:, [23, 24]], axis=1)
        wrist = seq[:, 16] - hip
        swing = np.linalg.norm(wrist[76] - wrist[75])
        print(f"{label}: min toe {foot.min():.3f}..{foot.max():.3f} m, "
              f"ankle jumps L/R {step[0]:.3f}/{step[1]:.3f} m, "
              f"relative wrist movement at frame 76: {swing:.3f} m")


if __name__ == "__main__":
    main()
