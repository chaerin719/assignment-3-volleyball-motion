"""교수님 예제 p1_create_raw_keypoints.py의 로컬 영상용 추출."""

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {args.video}")

    rows = []
    frame_index = 0
    fps = capture.get(cv2.CAP_PROP_FPS)
    try:
        # 교수님 예제의 BlazePose 설정을 그대로 사용한다.
        with mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if result.pose_world_landmarks:
                    for index, point in enumerate(result.pose_world_landmarks.landmark):
                        # Unity 방향에 맞춰 y축을 뒤집고 원본 프레임 번호를 유지한다.
                        rows.append((frame_index, index, point.x, -point.y, point.z, point.visibility))
                frame_index += 1
    finally:
        capture.release()

    if not rows or fps <= 0:
        raise SystemExit("3D 키포인트 또는 영상 프레임 속도를 얻지 못했습니다.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # data 배열의 열 순서는 교수님 예제와 동일하다.
    np.savez(args.output, data=np.asarray(rows), fps=fps, frame_count=frame_index)
    print(f"{frame_index} frames at {fps:g} fps, {len(rows)} landmarks → {args.output}")


if __name__ == "__main__":
    main()
