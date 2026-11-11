"""Turn per-frame detections into events: runs of seconds in which something happens."""

from dataclasses import dataclass

from vi_tracker.detect import Detection, FrameDetector, overlap
from vi_tracker.frames import Frame, SecondUnit

PERSON = "person"
VEHICLES = frozenset({"car", "truck", "bus", "motorcycle", "bicycle"})
MIN_VEHICLE_AREA = 0.01
STILL_OVERLAP = 0.9


@dataclass(frozen=True)
class UnitActivity:
    """Gate verdict for one second-unit and the frame that shows it best."""

    unit: SecondUnit
    active: bool
    frame: Frame


@dataclass(frozen=True)
class Event:
    """Consecutive second-units of one shot that are described together."""

    index: int
    units: tuple[SecondUnit, ...]
    frames: tuple[Frame, ...]

    @property
    def shot(self) -> int:
        """Index of the shot the event belongs to."""
        return self.units[0].shot.index


def is_active(previous: list[Detection] | None, current: list[Detection]) -> bool:
    """Decide whether a frame shows activity.

    A person always counts. A vehicle counts only when it is big enough to be
    in the scene (not a distant parked car) and has moved or appeared since
    the previous frame, so a parked vehicle does not keep the gate open.

    Args:
        previous: Detections of the preceding frame in the same shot, or None.
        current: Detections of this frame.
    """
    if any(d.label == PERSON for d in current):
        return True
    if previous is None:
        return False
    for vehicle in current:
        if vehicle.label not in VEHICLES or vehicle.area < MIN_VEHICLE_AREA:
            continue
        earlier = [p for p in previous if p.label in VEHICLES]
        if all(overlap(vehicle, p) < STILL_OVERLAP for p in earlier):
            return True
    return False


def _person_score(detections: list[Detection]) -> float:
    return max((d.confidence for d in detections if d.label == PERSON), default=0.0)


def gate_units(units: list[SecondUnit], detector: FrameDetector) -> list[UnitActivity]:
    """Run the detector over every frame and mark which units show activity.

    Args:
        units: Second-units in time order.
        detector: Local detector.

    Returns:
        One verdict per unit. `frame` is the frame with the clearest person,
        or the middle frame when nobody is visible.
    """
    verdicts: list[UnitActivity] = []
    previous: list[Detection] | None = None
    previous_shot: int | None = None
    for unit in units:
        if unit.shot.index != previous_shot:
            previous, previous_shot = None, unit.shot.index
        active = False
        best = unit.frames[len(unit.frames) // 2]
        best_score = 0.0
        for frame in unit.frames:
            detections = detector.detect(frame)
            active = active or is_active(previous, detections)
            score = _person_score(detections)
            if score > best_score:
                best, best_score = frame, score
            previous = detections
        verdicts.append(UnitActivity(unit, active, best))
    return verdicts


def _keep_mask(active: list[bool], pad_before: int, pad_after: int, max_gap: int) -> list[bool]:
    keep = list(active)
    last_active: int | None = None
    for i, flag in enumerate(active):
        if not flag:
            continue
        if last_active is not None and i - last_active - 1 <= max_gap:
            keep[last_active:i] = [True] * (i - last_active)
        last_active = i
    for i, flag in enumerate(active):
        if flag:
            keep[max(0, i - pad_before) : i + pad_after + 1] = [True] * (
                min(len(keep), i + pad_after + 1) - max(0, i - pad_before)
            )
    return keep


def build_events(
    verdicts: list[UnitActivity],
    pad_before: int = 1,
    pad_after: int = 2,
    max_gap: int = 2,
    max_units: int = 20,
) -> list[Event]:
    """Group active units into events, shot by shot.

    Short idle gaps inside an activity are bridged, and each event is padded
    so the model sees the scene just before and just after. A shot with no
    activity still yields a one-unit event, so its setting gets described.

    Args:
        verdicts: Output of `gate_units`, in time order.
        pad_before: Idle units to include before the first active one.
        pad_after: Idle units to include after the last active one.
        max_gap: Idle runs up to this long between active units are bridged.
        max_units: Longer events are split so one request stays small.

    Returns:
        Events in time order; an event never spans two shots.
    """
    if max_units < 1:
        raise ValueError("max_units must be at least 1")
    shots: dict[int, list[UnitActivity]] = {}
    for verdict in verdicts:
        shots.setdefault(verdict.unit.shot.index, []).append(verdict)
    events: list[Event] = []
    for members in shots.values():
        keep = _keep_mask([m.active for m in members], pad_before, pad_after, max_gap)
        if not any(keep):
            keep[0] = True
        run: list[UnitActivity] = []
        for member, flag in zip([*members, None], [*keep, False], strict=True):
            if flag and member is not None:
                run.append(member)
            if run and (not flag or len(run) == max_units):
                events.append(
                    Event(len(events), tuple(m.unit for m in run), tuple(m.frame for m in run))
                )
                run = []
    return events
