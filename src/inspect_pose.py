"""원본 관절 궤적과 가시성으로 확인할 구간을 찾는다."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


JOINTS = {15: "Left wrist", 16: "Right wrist", 27: "Left ankle", 28: "Right ankle"}
VISIBILITY_REVIEW_THRESHOLD = 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keypoints", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()

    with np.load(args.keypoints) as archive:
        data = archive["data"]
        fps = float(archive["fps"])
        frame_count = int(archive["frame_count"])

    detected = np.unique(data[:, 0]).size
    print(f"Pose detected: {detected}/{frame_count} frames")
    time = np.arange(frame_count) / fps
    figure, axes = plt.subplots(len(JOINTS), 2, figsize=(11, 8), sharex=True)
    for (index, label), (position_axis, visibility_axis) in zip(JOINTS.items(), axes):
        points = data[data[:, 1] == index]
        # 검출되지 않은 프레임은 그래프에서도 빈 구간으로 남긴다.
        series = np.full((frame_count, 4), np.nan)
        series[points[:, 0].astype(int)] = points[:, 2:6]
        for coordinate, name in enumerate(("X", "Y", "Z")):
            position_axis.plot(time, series[:, coordinate], label=name)
        position_axis.set_ylabel(f"{label}\nPosition (m)")
        visibility_axis.plot(time, series[:, 3], color="tab:purple")
        visibility_axis.axhline(VISIBILITY_REVIEW_THRESHOLD, color="gray", linestyle="--")
        visibility_axis.set_ylim(-0.03, 1.03)

        # 급변은 영상에서 확인할 후보이며, 그 자체로 추적 오류를 뜻하지 않는다.
        step = np.linalg.norm(np.diff(series[:, :3], axis=0), axis=1)
        valid = np.flatnonzero(np.isfinite(step))
        low = np.count_nonzero(series[:, 3] < VISIBILITY_REVIEW_THRESHOLD)
        largest = sorted(valid, key=lambda frame: step[frame], reverse=True)[:3]
        candidates = ", ".join(
            f"{frame + 1} ({time[frame + 1]:.2f}s, {step[frame]:.3f}m)"
            for frame in largest
        )
        print(f"{label}: low visibility {low}/{len(points)}, largest steps: {candidates}")

    axes[0, 0].legend(ncol=3)
    axes[0, 0].set_title("Hip-centered 3D coordinates")
    axes[0, 1].set_title("Landmark visibility")
    for axis in axes[-1]:
        axis.set_xlabel("Video time (s)")
    figure.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
