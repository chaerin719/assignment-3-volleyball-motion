"""발목 급변 구간의 원본 프레임과 보정 전후의 3D 모션을 시각화한다."""

from pathlib import Path

import cv2
from matplotlib import animation
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EDGES = sorted(mp.solutions.pose.POSE_CONNECTIONS)


def plot_video_frames():
    capture = cv2.VideoCapture(str(ROOT / "input/volleyball.mp4"))
    if not capture.isOpened():
        raise RuntimeError("배구 영상을 열 수 없습니다.")
    fps = capture.get(cv2.CAP_PROP_FPS)
    figure = Figure(figsize=(10, 4.1), layout="constrained")
    axes = figure.subplots(1, 3)
    target_frames = (18, 19, 20)
    try:
        # 원본 추출과 같은 설정으로 2D 검출 위치를 얻는다.
        with mp.solutions.pose.Pose(model_complexity=2) as pose:
            for index in range(target_frames[-1] + 1):
                success, frame = capture.read()
                if not success:
                    raise RuntimeError(f"프레임 {index}을 읽을 수 없습니다.")
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)
                if index not in target_frames:
                    continue
                if not result.pose_landmarks:
                    raise RuntimeError(f"프레임 {index}에 검출 좌표가 없습니다.")

                axis = axes[target_frames.index(index)]
                height, width = rgb.shape[:2]
                axis.imshow(rgb)
                # 영상 좌표에서 무릎과 발목을 연결하고, 양쪽 발목에 같은 색을 사용한다.
                points = result.pose_landmarks.landmark
                for knee, ankle, color in ((25, 27, "#23e4ff"), (26, 28, "#ffb534")):
                    xs = [points[joint].x * width for joint in (knee, ankle)]
                    ys = [points[joint].y * height for joint in (knee, ankle)]
                    axis.plot(xs, ys, color=color, linewidth=2)
                    axis.scatter(xs[-1], ys[-1], color=color, edgecolors="#1c2430", s=70)
                center = points[24].x * width
                axis.set(xlim=(center - 300, center + 300),
                         ylim=(min(height, max(points[i].y for i in (27, 28)) * height + 140),
                               points[24].y * height - 90),
                         title=f"Frame {index}  ·  {index / fps:.2f} s")
                axis.set_axis_off()
    finally:
        capture.release()
    figure.savefig(ROOT / "visualization/volleyball_ankle_overlay.png", dpi=155)


def animate_motion():
    with np.load(ROOT / "output/volleyball_raw.npz") as source:
        raw = source["data"][:, 2:5].reshape(-1, 33, 3)
        fps = float(source["fps"])
    final = np.load(ROOT / "output/volleyball_median5_height_corrected.npy")
    figure = Figure(figsize=(11, 5.5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = [figure.add_subplot(1, 2, index, projection="3d") for index in (1, 2)]
    panels = zip(axes, ("Raw · hip-centered", "Median 5 + height · toe-aligned"),
                 ("#136fba", "#c35616"))
    artists = []
    for axis, title, color in panels:
        axis.set(title=title, xlabel="X (m)", ylabel="Depth (m)", zlabel="Height (m)",
                 xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), zlim=(-1.05, 1.85),
                 xticks=(-1, 0, 1), yticks=(-1, 0, 1), zticks=(-1, 0, 1))
        axis.set_box_aspect((2.1, 2.1, 2.9))
        axis.view_init(elev=16, azim=-48)
        # 두 패널의 시점과 축 범위를 동일하게 유지한다.
        artists.append([axis.plot([], [], [], color=color, linewidth=2)[0] for _ in EDGES])
    label = figure.suptitle("")

    def update(index):
        for motion, lines in zip((raw, final), artists):
            for (start, end), line in zip(EDGES, lines):
                segment = motion[index, [start, end]]
                line.set_data_3d(segment[:, 0], segment[:, 2], segment[:, 1])
        label.set_text(f"Volleyball motion     {index / fps:.2f} s")
        return artists

    movie = animation.FuncAnimation(figure, update, frames=range(len(raw)), blit=False)
    movie.save(ROOT / "visualization/volleyball_motion_comparison.mp4",
               writer=animation.FFMpegWriter(fps=fps, codec="libx264",
                                              extra_args=["-pix_fmt", "yuv420p"]), dpi=100)


if __name__ == "__main__":
    plot_video_frames()
    animate_motion()
