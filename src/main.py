

import cv2
import time
from collections import deque
import numpy as np

from detector import BallDetector
from input_source import get_input_source
from config import (
    WINDOW_NAME,
    VIDEO_DISPLAY_WIDTH,
    VIDEO_DISPLAY_HEIGHT,
    OUTPUT_VIDEO_PATH,
    OUTPUT_FPS
)


# --------------------------------------------------------
# Draw Modern Analytics Card
# --------------------------------------------------------

def draw_card(img, x, y, w, h, title, value, value_color):

    # Card background
    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        (48, 48, 48),
        -1
    )

    # Border
    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        (90, 90, 90),
        1
    )

    # Small title
    cv2.putText(
        img,
        title,
        (x + 15, y + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 180, 180),
        1,
        cv2.LINE_AA
    )

    # Large value
    cv2.putText(
        img,
        value,
        (x + 15, y + 65),
        cv2.FONT_HERSHEY_DUPLEX,
        0.95,
        value_color,
        2,
        cv2.LINE_AA
    )


def main():

    cap, is_video = get_input_source()

    if cap is None:
        print("Program Closed.")
        return

    if not cap.isOpened():
        print("Error: Cannot open source!")
        return

    detector = BallDetector(is_video)

    prev_time = time.time()
    fps_history = deque(maxlen=30)

    writer = None

    PANEL_WIDTH = 320

    while True:

        success, frame = cap.read()

        if not success:
            print("Finished")
            break

        # ---------------- FPS ----------------

        current_time = time.time()

        fps = 1 / (current_time - prev_time)

        prev_time = current_time

        fps_history.append(fps)

        average_fps = sum(fps_history) / len(fps_history)

        # ---------------- Detection ----------------

        frame, ball_count, highest_conf, frame_number = detector.process_frame(
            frame,
            average_fps
        )

        # ---------------- Resize ----------------

        if is_video:

            display_frame = cv2.resize(
                frame,
                (VIDEO_DISPLAY_WIDTH, VIDEO_DISPLAY_HEIGHT)
            )

        else:
            display_frame = frame

        video_h, video_w = display_frame.shape[:2]

        # ======================================================
        # Canvas
        # ======================================================

        canvas = np.full(
            (video_h, video_w + PANEL_WIDTH, 3),
            25,
            dtype=np.uint8
        )

        canvas[:, :video_w] = display_frame

        # Vertical separator
        cv2.line(
            canvas,
            (video_w, 0),
            (video_w, video_h),
            (80, 80, 80),
            2
        )

        panel_x = video_w + 20

        # ======================================================
        # Title
        # ======================================================

        cv2.putText(
            canvas,
            "BALL DETECTION",
            (panel_x, 45),
            cv2.FONT_HERSHEY_DUPLEX,
            0.9,
            (0, 215, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            canvas,
            "Vision Analytics",
            (panel_x, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 180),
            1,
            cv2.LINE_AA
        )

        # ------------------------------------------------------
        # Dynamic Colors
        # ------------------------------------------------------

        if average_fps > 30:
            fps_color = (0, 255, 0)
        elif average_fps >= 20:
            fps_color = (0, 220, 255)
        else:
            fps_color = (0, 0, 255)

        confidence_percent = highest_conf * 100

        if confidence_percent > 90:
            conf_color = (0, 255, 0)
        elif confidence_percent >= 75:
            conf_color = (0, 180, 255)
        else:
            conf_color = (0, 0, 255)

        # ======================================================
        # Cards
        # ======================================================

        card_width = PANEL_WIDTH - 40
        card_height = 82

        draw_card(
            canvas,
            panel_x,
            100,
            card_width,
            card_height,
            "FPS",
            f"{average_fps:.1f}",
            fps_color
        )

        draw_card(
            canvas,
            panel_x,
            195,
            card_width,
            card_height,
            "BALLS",
            str(ball_count),
            (255, 255, 255)
        )

        draw_card(
            canvas,
            panel_x,
            290,
            card_width,
            card_height,
            "CONFIDENCE",
            f"{confidence_percent:.0f}%",
            conf_color
        )

        # STATUS CARD

        cv2.rectangle(
            canvas,
            (panel_x, 385),
            (panel_x + card_width, 467),
            (48, 48, 48),
            -1
        )

        cv2.rectangle(
            canvas,
            (panel_x, 385),
            (panel_x + card_width, 467),
            (90, 90, 90),
            1
        )

        cv2.putText(
            canvas,
            "STATUS",
            (panel_x + 15, 410),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 180),
            1,
            cv2.LINE_AA
        )

        cv2.circle(
            canvas,
            (panel_x + 22, 442),
            7,
            (0, 255, 0),
            -1
        )

        cv2.putText(
            canvas,
            "LIVE",
            (panel_x + 42, 448),
            cv2.FONT_HERSHEY_DUPLEX,
            0.75,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        # Frame Number

        cv2.putText(
            canvas,
            f"Frame : {frame_number}",
            (panel_x, video_h - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (170, 170, 170),
            1,
            cv2.LINE_AA
        )

        # ---------------- Video Writer ----------------

        if writer is None and is_video:

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                OUTPUT_VIDEO_PATH,
                fourcc,
                OUTPUT_FPS,
                (canvas.shape[1], canvas.shape[0])
            )

        if writer is not None:
            writer.write(canvas)

        cv2.imshow(WINDOW_NAME, canvas)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()

    if writer is not None:
        writer.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()