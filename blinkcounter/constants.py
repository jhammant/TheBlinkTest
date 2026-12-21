"""Constants for blink detection and classification."""

# dlib 68-landmark eye indices (used in face_tracker.py directly)
# Left eye: 36-41, Right eye: 42-47

# Eye Aspect Ratio (EAR) thresholds
EAR_BLINK_THRESHOLD = 0.22

# Blink timing constraints
MIN_BLINK_DURATION_MS = 50   # Below = noise
MAX_BLINK_DURATION_MS = 650  # Includes gradual reopening, rejects sustained closures

# Consecutive frames below threshold required to register a blink
CONSECUTIVE_FRAMES_FOR_BLINK = 2  # Requires 2+ frames below threshold

# Video processing
VIDEO_FRAME_SKIP = 1  # Process every frame for maximum accuracy

# Face re-identification
FACE_MATCH_TOLERANCE = 0.6  # Maximum encoding distance before tracks must stay separate

# Blink rate classification (blinks per minute)
CLASSIFICATION_VERY_LOW_MAX = 10
CLASSIFICATION_LOW_MAX = 15
CLASSIFICATION_NORMAL_MAX = 20
# Above NORMAL_MAX = High

# Person labels
PERSON_LABELS = [chr(i) for i in range(ord("A"), ord("Z") + 1)]  # A-Z
