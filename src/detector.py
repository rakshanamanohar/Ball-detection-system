

from ultralytics import YOLO
import cv2

from config import (
    MODEL_PATH,
    BALL_CLASS,
    IMAGE_SIZE,
    VIDEO_CONFIDENCE,
    VIDEO_DETECT_EVERY,
    WEBCAM_CONFIDENCE,
    WEBCAM_DETECT_EVERY,
)


class BallDetector:

    def __init__(self, is_video):

        self.model = YOLO(MODEL_PATH)

        self.frame_count = 0
        self.last_boxes = []

        # Ball trajectory
        self.ball_positions = []
        self.max_trail_length = 50

        self.is_video = is_video

        if self.is_video:
            self.confidence = VIDEO_CONFIDENCE
            self.detect_every = VIDEO_DETECT_EVERY
        else:
            self.confidence = WEBCAM_CONFIDENCE
            self.detect_every = WEBCAM_DETECT_EVERY

    def process_frame(self, frame, fps):

        self.frame_count += 1

        # ---------------------------------------------------
        # YOLO Detection (UNCHANGED)
        # ---------------------------------------------------

        if self.frame_count % self.detect_every == 0:

            results = self.model(
                frame,
                conf=self.confidence,
                imgsz=IMAGE_SIZE,
                classes=[BALL_CLASS],
                verbose=False
            )

            self.last_boxes = []

            for box in results[0].boxes:

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                confidence = float(box.conf[0])

                self.last_boxes.append(
                    (x1, y1, x2, y2, confidence)
                )

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                self.ball_positions.append((center_x, center_y))

                if len(self.ball_positions) > self.max_trail_length:
                    self.ball_positions.pop(0)

        # ---------------------------------------------------
        # Smooth Fading Trajectory
        # ---------------------------------------------------

        total = len(self.ball_positions)

        for i in range(1, total):

            progress = i / total

            thickness = max(1, int(1 + progress * 4))

            green = int(90 + progress * 165)

            color = (0, green, 0)

            cv2.line(
                frame,
                self.ball_positions[i - 1],
                self.ball_positions[i],
                color,
                thickness,
                cv2.LINE_AA
            )

        # ---------------------------------------------------
        # Draw Detection
        # ---------------------------------------------------

        highest_conf = 0

        for x1, y1, x2, y2, confidence in self.last_boxes:

            highest_conf = max(highest_conf, confidence)

            # Bounding Box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3,
                cv2.LINE_AA
            )

            # Ball Center
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            cv2.circle(
                frame,
                (cx, cy),
                5,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

            cv2.circle(
                frame,
                (cx, cy),
                2,
                (255, 255, 255),
                -1,
                cv2.LINE_AA
            )

            # Filled Label
            label = f"BALL {confidence * 100:.0f}%"

            (tw, th), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_DUPLEX,
                0.55,
                1
            )

            label_y = max(y1 - 12, th + 12)

            cv2.rectangle(
                frame,
                (x1, label_y - th - 10),
                (x1 + tw + 16, label_y + 4),
                (0, 255, 0),
                -1
            )

            cv2.putText(
                frame,
                label,
                (x1 + 8, label_y - 3),
                cv2.FONT_HERSHEY_DUPLEX,
                0.55,
                (25, 25, 25),
                1,
                cv2.LINE_AA
            )

        return (
            frame,
            len(self.last_boxes),
            highest_conf,
            self.frame_count
        )