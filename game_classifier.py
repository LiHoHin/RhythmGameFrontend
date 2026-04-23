"""
Simple Rock-Paper-Scissors classifier using MediaPipe hand landmarks.
Functions:
 - classify(hand_landmarks, image_w, image_h) -> 'rock'|'paper'|'scissors'|'unknown'

This uses landmark tips and pip joints to detect which fingers are up.
"""
from typing import Optional

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [2, 6, 10, 14, 18]

def _landmark_to_xy(lm, w, h):
    return int(lm.x * w), int(lm.y * h)

def classify(hand_landmarks, image_w: int, image_h: int) -> Optional[str]:
    """Classify a single hand as 'rock', 'paper', 'scissors', or None for unknown.

    hand_landmarks: a mediapipe.framework.formats.landmark_pb2.NormalizedLandmarkList
    image_w/image_h: used to convert normalized coords when needed (thumb uses x-direction).
    """
    if not hand_landmarks:
        return None

    lm = hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks

    # The mirrored webcam feed and thumb orientation make thumb-based rules unstable.
    # Classify using the four non-thumb fingers only.
    index_up = lm[8].y < lm[6].y
    middle_up = lm[12].y < lm[10].y
    ring_up = lm[16].y < lm[14].y
    pinky_up = lm[20].y < lm[18].y

    # Scissors: index and middle up, ring and pinky down.
    if index_up and middle_up and not ring_up and not pinky_up:
        return 'scissors'

    # Paper: all four fingers up.
    if index_up and middle_up and ring_up and pinky_up:
        return 'paper'

    # Rock: all four fingers down.
    if not index_up and not middle_up and not ring_up and not pinky_up:
        return 'rock'

    # Fallback: unknown
    return None

if __name__ == '__main__':
    pass
