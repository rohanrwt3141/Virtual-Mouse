
import os
import math
import cv2 as cv
import mediapipe as mp
import av
import streamlit as st

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def fingers_up(lm):
    up = []
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        up.append(dist(lm[0], lm[tip]) > dist(lm[0], lm[pip]))
    return up


def get_gesture(lm):
    index, middle, ring, pinky = fingers_up(lm)

    hand_size = dist(lm[0], lm[9])
    pinch = dist(lm[4], lm[8]) < 0.3 * hand_size

    if pinch:
        return "DRAG"

    if index and not middle and not ring and not pinky:
        return "MOVE"

    if index and middle and not ring and not pinky:
        return "LEFT CLICK"

    if index and middle and ring and not pinky:
        return "RIGHT CLICK"

    if index and middle and ring and pinky:
        return "SCROLL"

    if index and pinky and not middle and not ring:
        return "DOUBLE CLICK"

    if not any([index, middle, ring, pinky]):
        return "PAUSE"

    return "NONE"


class HandGestureProcessor(VideoProcessorBase):

    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "hand_landmarker.task not found in project folder"
            )

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=MODEL_PATH
            ),
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )

        self.detector = vision.HandLandmarker.create_from_options(options)

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")
        image = cv.flip(image, 1)

        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = self.detector.detect(mp_image)

        gesture = "NO HAND"

        if result.hand_landmarks:

            lm = result.hand_landmarks[0]
            gesture = get_gesture(lm)

            h, w = image.shape[:2]

            # Draw hand landmarks
            for point in lm:
                x = int(point.x * w)
                y = int(point.y * h)
                cv.circle(image, (x, y), 3, (0, 255, 0), -1)

            # Highlight index finger
            cv.circle(
                image,
                (int(lm[8].x * w), int(lm[8].y * h)),
                8,
                (0, 0, 255),
                -1
            )

        cv.putText(
            image,
            "Gesture: " + gesture,
            (10, 35),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


def handDetection(frame_box=None):

    st.subheader("Virtual Mouse - Hand Gesture Detection")

    st.info(
        "Allow camera access and show your hand to detect gestures."
    )

    webrtc_streamer(
        key="virtual-mouse-camera",
        video_processor_factory=HandGestureProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )
