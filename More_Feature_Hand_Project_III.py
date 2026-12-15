
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import cv2 as cv
import mediapipe as mp
import av
import streamlit as st

from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

try:
    import pyautogui as pt
except Exception:
    pt = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "hand_landmarker.task"
)

if pt is not None:
    pt.PAUSE = 0


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def fingers_up(lm):
    # finger is UP when its tip is farther from the wrist than its middle joint
    up = []
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        up.append(dist(lm[0], lm[tip]) > dist(lm[0], lm[pip]))
    return up


def get_gesture(lm):
    index, middle, ring, pinky = fingers_up(lm)

    # pinch = thumb tip touches index tip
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

    return "NONE"


class HandGestureProcessor(VideoProcessorBase):

    def __init__(self):

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=MODEL_PATH
            ),
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )

        self.detector = vision.HandLandmarker.create_from_options(
            options
        )

        # Original mouse-control variables
        self.mouse_enabled = False
        self.screen_w = 0
        self.screen_h = 0

        if pt is not None:
            try:
                self.screen_w, self.screen_h = pt.size()
                self.mouse_enabled = True
            except Exception:
                self.mouse_enabled = False

        self.margin = 0.15
        self.smooth = 4
        self.old_x = self.old_y = None
        self.scroll_y = None
        self.dragging = False
        self.last_gesture = "NONE"
        self.hold = 0

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        frame_image = cv.flip(image, 1)

        rgb = cv.cvtColor(frame_image, cv.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = self.detector.detect(mp_image)

        gesture = "NONE"
        lm = None

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            gesture = get_gesture(lm)

            h, w = frame_image.shape[:2]

            cv.circle(
                frame_image,
                (int(lm[8].x * w), int(lm[8].y * h)),
                8,
                (0, 255, 0),
                -1
            )

        # Count how long the same gesture is held
        if gesture == self.last_gesture:
            self.hold += 1
        else:
            self.hold = 1

        self.last_gesture = gesture

        # Original mouse logic
        # Works when Streamlit is running locally with a desktop display
        if self.mouse_enabled:

            try:

                # Release mouse button when pinch ends
                if self.dragging and gesture != "DRAG":
                    pt.mouseUp()
                    self.dragging = False

                if lm is not None:

                    # MOVE and DRAG
                    if gesture in ("MOVE", "DRAG") and self.hold >= 2:

                        x = (
                            (lm[8].x - self.margin)
                            / (1 - 2 * self.margin)
                            * self.screen_w
                        )

                        y = (
                            (lm[8].y - self.margin)
                            / (1 - 2 * self.margin)
                            * self.screen_h
                        )

                        x = max(10, min(self.screen_w - 10, x))
                        y = max(10, min(self.screen_h - 10, y))

                        if self.old_x is None:
                            self.old_x, self.old_y = x, y

                        self.old_x += (x - self.old_x) / self.smooth
                        self.old_y += (y - self.old_y) / self.smooth

                        pt.moveTo(
                            int(self.old_x),
                            int(self.old_y)
                        )

                    # DRAG
                    if (
                        gesture == "DRAG"
                        and self.hold == 3
                        and not self.dragging
                    ):
                        pt.mouseDown()
                        self.dragging = True

                    # CLICKS
                    elif gesture == "LEFT CLICK" and self.hold == 5:
                        pt.click(button="left")

                    elif gesture == "RIGHT CLICK" and self.hold == 5:
                        pt.click(button="right")

                    elif gesture == "DOUBLE CLICK" and self.hold == 5:
                        pt.doubleClick()

                    # SCROLL
                    elif gesture == "SCROLL" and self.hold >= 2:

                        if self.scroll_y is None:
                            self.scroll_y = lm[9].y

                        diff = lm[9].y - self.scroll_y

                        if diff < -0.05:
                            pt.scroll(3)

                        elif diff > 0.05:
                            pt.scroll(-3)

                if gesture not in ("MOVE", "DRAG"):
                    self.old_x = self.old_y = None

                if gesture != "SCROLL":
                    self.scroll_y = None

            except pt.FailSafeException:
                self.dragging = False

            except Exception:
                pass

        else:
            # Mouse control unavailable on cloud server
            cv.putText(
                frame_image,
                "Mouse control unavailable on cloud",
                (10, 65),
                cv.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2
            )

        cv.putText(
            frame_image,
            gesture,
            (10, 30),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        return av.VideoFrame.from_ndarray(
            frame_image,
            format="bgr24"
        )

    def __del__(self):
        try:
            self.detector.close()
        except Exception:
            pass


def handDetection(frame_box=None):

    st.subheader("Virtual Mouse")

    st.write("Allow camera access to start hand gesture detection.")

    webrtc_streamer(
        key="virtual-mouse-camera",
        video_processor_factory=HandGestureProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )
