import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import cv2 as cv
import mediapipe as mp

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
    return up         # [index, middle, ring, pinky]


def get_gesture(lm):
    index, middle, ring, pinky = fingers_up(lm)

    # pinch = thumb tip touches index tip (measured relative to hand size)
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
    return "NONE"     # fist or unknown pose = do nothing


def handDetection(frame_box):
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cam = cv.VideoCapture(0)
    if not cam.isOpened():
        detector.close()
        raise RuntimeError("Cannot open camera")

    screen_w, screen_h = pt.size()
    margin = 0.15          # unused border of the camera view
    smooth = 4             # higher = smoother cursor
    old_x = old_y = None
    scroll_y = None        # hand height when scroll gesture started
    dragging = False
    last_gesture = "NONE"
    hold = 0               # how many frames the same gesture was held

    try:
        while True:
            ret, image = cam.read()
            if not ret:
                break

            frame = cv.flip(image, 1)
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)

            gesture = "NONE"
            lm = None
            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                gesture = get_gesture(lm)
                h, w = frame.shape[:2]
                cv.circle(frame, (int(lm[8].x * w), int(lm[8].y * h)), 8, (0, 255, 0), -1)

            # count how long the same gesture is held (avoids accidental actions)
            if gesture == last_gesture:
                hold += 1
            else:
                hold = 1
            last_gesture = gesture

            # release the mouse button when the pinch ends or the hand disappears
            if dragging and gesture != "DRAG":
                pt.mouseUp()
                dragging = False

            if lm is not None:
                # ---- MOVE and DRAG: cursor follows the index finger
                if gesture in ("MOVE", "DRAG") and hold >= 2:
                    x = (lm[8].x - margin) / (1 - 2 * margin) * screen_w
                    y = (lm[8].y - margin) / (1 - 2 * margin) * screen_h
                    x = max(10, min(screen_w - 10, x))     # stay away from screen corners
                    y = max(10, min(screen_h - 10, y))
                    if old_x is None:
                        old_x, old_y = x, y
                    old_x += (x - old_x) / smooth          # smooth movement
                    old_y += (y - old_y) / smooth
                    pt.moveTo(int(old_x), int(old_y))

                # ---- DRAG: hold the left button while pinching
                if gesture == "DRAG" and hold == 3 and not dragging:
                    pt.mouseDown()
                    dragging = True

                # ---- CLICKS: fire only once per hold
                elif gesture == "LEFT CLICK" and hold == 5:
                    pt.click(button="left")
                elif gesture == "RIGHT CLICK" and hold == 5:
                    pt.click(button="right")
                elif gesture == "DOUBLE CLICK" and hold == 5:
                    pt.doubleClick()

                # ---- SCROLL: hand above start point = scroll up, below = scroll down
                elif gesture == "SCROLL" and hold >= 2:
                    if scroll_y is None:
                        scroll_y = lm[9].y
                    diff = lm[9].y - scroll_y
                    if diff < -0.05:
                        pt.scroll(3)
                    elif diff > 0.05:
                        pt.scroll(-3)

            if gesture not in ("MOVE", "DRAG"):
                old_x = old_y = None
            if gesture != "SCROLL":
                scroll_y = None

            cv.putText(frame, gesture, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            frame_box.image(frame, channels="BGR")   # also lets Streamlit stop the loop

    except pt.FailSafeException:
        pass                                          # mouse thrown into a corner = stop
    finally:
        if dragging:
            pt.mouseUp()                              # never leave the button stuck down
        cam.release()
        detector.close()
