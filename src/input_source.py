import cv2
import os
from config import WEBCAM_WIDTH, WEBCAM_HEIGHT


def get_input_source():

    print("\n" + "=" * 45)
    print("        BALL DETECTION SYSTEM")
    print("=" * 45)
    print("1. Live Webcam")
    print("2. Select Video")
    print("3. Exit")
    print("=" * 45)

    choice = input("Enter your choice: ")

    # -----------------------------
    # WEBCAM
    # -----------------------------
    if choice == "1":

        cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WEBCAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_HEIGHT)

        return cap, False

    # -----------------------------
    # VIDEO
    # -----------------------------
    elif choice == "2":

        video_folder = "videos"

        videos = sorted([
            file for file in os.listdir(video_folder)
            if file.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
        ])

        if len(videos) == 0:
            print("\nNo videos found inside 'videos' folder.")
            return None, None

        print("\nAvailable Videos\n")

        for i, video in enumerate(videos, start=1):
            print(f"{i}. {video}")

        try:
            index = int(input("\nChoose video number: ")) - 1

        except ValueError:
            print("Invalid input.")
            return None, None

        if index < 0 or index >= len(videos):
            print("Invalid selection.")
            return None, None

        selected = os.path.join(video_folder, videos[index])

        print(f"\nOpening: {videos[index]}\n")

        cap = cv2.VideoCapture(selected)

        return cap, True

    # -----------------------------
    # EXIT
    # -----------------------------
    elif choice == "3":

        return None, None

    else:

        print("Invalid choice.")
        return None, None