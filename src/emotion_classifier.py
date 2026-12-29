import numpy as np

EMOTION_LABELS = ["angry", "fearful", "happy", "neutral", "sad", "surprised"]

VAD_MAP = {
    "angry":     {"valence": -0.43, "arousal": 0.67, "dominance": 0.34},
    "fearful":   {"valence": -0.64, "arousal": 0.60, "dominance": -0.43},
    "happy":     {"valence": 0.76,  "arousal": 0.48, "dominance": 0.35},
    "neutral":   {"valence": 0.00,  "arousal": 0.00, "dominance": 0.00},
    "sad":       {"valence": -0.63, "arousal": -0.27, "dominance": -0.33},
    "surprised": {"valence": 0.40,  "arousal": 0.67, "dominance": -0.13},
}


def compute_mob_score(emotion_probs):
    """Compute mob score from 6D emotion probability vector.

    Maps emotion distribution → VAD space via weighted sum, then:
        mob_score = (arousal * 0.6) + (|negative_valence| * 0.4)
    Range [0, 0.616]: neutral is 0 and all-fearful is the maximum. Happy crowds score 0.288,
    above sad ones (0.090), because the score follows arousal.
    """
    arousal = sum(float(emotion_probs[i]) * VAD_MAP[e]["arousal"] for i, e in enumerate(EMOTION_LABELS))
    valence = sum(float(emotion_probs[i]) * VAD_MAP[e]["valence"] for i, e in enumerate(EMOTION_LABELS))
    mob_score = (arousal * 0.6) + (abs(min(valence, 0)) * 0.4)
    return float(mob_score)


def aggregate_group_emotions(face_probs_list, face_areas):
    """Aggregate per-face 6D emotion probabilities into a single group vector.

    Each face's probability vector is weighted by its bounding-box area,
    giving larger (closer) faces more influence on the group state.

    Args:
        face_probs_list: list of 6D numpy arrays (emotion probabilities per face)
        face_areas: list of face bounding-box areas (pixels^2)

    Returns:
        6D numpy array: area-weighted average emotion probability vector.
    """
    if not face_probs_list:
        return np.zeros(6)
    total_area = sum(face_areas)
    if total_area == 0:
        weights = [1.0 / len(face_probs_list)] * len(face_probs_list)
    else:
        weights = [a / total_area for a in face_areas]
    group_probs = np.zeros(6)
    for probs, w in zip(face_probs_list, weights):
        group_probs += np.array(probs[:6]) * w
    return group_probs
