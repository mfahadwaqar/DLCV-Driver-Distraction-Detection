"""Combine the distraction classifier with detector evidence.

The classifier was trained on one camera view, so its raw output is a hypothesis:
object boxes and a second distinct person turn it into a supported claim, and
unsupported claims are marked unreliable instead of being hidden or forced to Safe.
Classifier IDs: 0 safe, 1 phone, 2 eating/drinking, 3 other object, 5 passenger.
"""

import math
from dataclasses import dataclass, field


ACTION_LABELS = {"Cell Phone Usage", "Eating or drinking", "Other object"}


@dataclass(frozen=True)
class FusionConfig:
    second_person_max_iou: float = 0.3
    second_person_max_containment: float = 0.6
    near_driver_margin: float = 0.15
    assist_prob: float = 0.25  # classifier score that an object box may upgrade
    confident_prob: float = 0.6
    safe_prob: float = 0.5
    # An in-domain (fine-tuned) classifier may be trusted without object boxes above this score;
    # the default is above 1, so the original behaviour is unchanged.
    classifier_reliable_prob: float = 1.01


@dataclass
class Decision:
    label: str
    confidence: float
    evidence: list = field(default_factory=list)
    reliable: bool = True


def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _intersection(a, b):
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def _iou(a, b):
    inter = _intersection(a, b)
    union = _area(a) + _area(b) - inter
    return inter / union if union else 0.0


def _containment(a, b):
    smaller = min(_area(a), _area(b))
    return _intersection(a, b) / smaller if smaller else 0.0


def _expand(b, margin):
    w, h = b[2] - b[0], b[3] - b[1]
    return [b[0] - w * margin, b[1] - h * margin, b[2] + w * margin, b[3] + h * margin]


def _validate(probs):
    for key, value in probs.items():
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid classifier probability for class {key}: {value}")


def fuse_distraction(probs, objects, face_found, head_turned, config=FusionConfig()):
    decision = _fuse(probs, objects, face_found, head_turned, config)
    if (
        not decision.reliable
        and decision.label in ACTION_LABELS
        and decision.confidence >= config.classifier_reliable_prob
    ):
        decision.reliable = True
        decision.evidence.append("high classifier confidence")
    return decision


def _fuse(probs, objects, face_found, head_turned, config):
    _validate(probs)
    people = [o for o in objects if o["name"] == "person"]
    driver = max(people, key=lambda o: o["confidence"])["box"] if people else None
    if not people and not face_found:
        return Decision("Unknown", 0.0, ["no driver observed"], False)

    def near(o):
        return driver is None or _intersection(
            o["box"], _expand(driver, config.near_driver_margin)
        ) > 0

    phone = [o for o in objects if o["name"] == "cell phone" and near(o)]
    drink = [o for o in objects if o["name"] in ("bottle", "cup") and near(o)]
    second_person = any(
        _iou(o["box"], driver) < config.second_person_max_iou
        and _containment(o["box"], driver) < config.second_person_max_containment
        for o in people
        if driver is not None and o["box"] != driver
    )
    p = {k: probs.get(k, 0.0) for k in (0, 1, 2, 3, 5)}
    top = max(p, key=p.get)

    if top == 1 or (phone and p[1] >= config.assist_prob):
        evidence = ["classifier phone"] + (["phone box near driver"] if phone else ["no phone box"])
        return Decision("Cell Phone Usage", p[1], evidence, bool(phone))
    if top == 2 or (drink and p[2] >= config.assist_prob):
        evidence = ["classifier drink"] + (["bottle/cup box near driver"] if drink else [])
        return Decision(
            "Eating or drinking", p[2], evidence, bool(drink) or p[2] >= config.confident_prob
        )
    if top == 5 and second_person:
        return Decision("Talking to passenger", p[5], ["classifier passenger", "second person"], True)
    if head_turned:
        return Decision("Gaze off road", 1.0, ["head turned beyond threshold"], True)
    if top == 5:
        return Decision(
            "Unknown", p[5], ["classifier says passenger", "no second person in view"], False
        )
    if top == 3:
        has_object = bool(phone or drink)
        return Decision("Other object", p[3], ["classifier other object"], has_object)
    return Decision("Safe driving", p[0], ["classifier safe"], p[0] >= config.safe_prob)
