"""Turn the colours of matched patches into three tables that map one camera's colours to another's."""

import json
from pathlib import Path

import cv2
import numpy as np

CHANNELS = ["blue", "green", "red"]  # the order OpenCV reads pictures in
LEVELS = np.arange(256)
FEWEST_TO_CHOOSE = 5  # patches; with fewer, gain and offset is used, no pair is dropped and nothing is judged
# How far the patches agree decides what is made of them: from GOOD a curve is allowed, under POOR nothing is changed.
# With fewer than MANY patches the line is less certain, so they have to agree better.
GOOD = 0.9
POOR = 0.6
POOR_WITH_FEW = 0.7
MANY = 20
# A wrong pair is this many times further from the line than the typical pair, and at least FAR_LEVELS away.
FAR = 4
FAR_LEVELS = 10


def cut_off(colours):
    """A channel close to 0 or 255 is cut off there, so its true value is unknown."""
    return (colours <= 1) | (colours >= 254)


def both_vary(x, y):
    """Samples that are all alike in one of the cameras show no gain, no curve and no agreement."""
    return np.ptp(x) >= 1 and np.ptp(y) >= 1


def line_table(x, y):
    """Gain and offset that give the samples the average and the spread they have in the other camera.

    Only an offset when the samples do not rise together. Least squares is not used, because it takes contrast
    away when the samples agree poorly.
    """
    rises = both_vary(x, y) and (x - x.mean()) @ (y - y.mean()) > 0
    gain = y.std() / x.std() if rises else 1
    return y.mean() + gain * (LEVELS - x.mean())


def isotonic_table(x, y):
    """The closest curve that never goes down. Outside the samples it runs parallel to the line."""
    places, place, counts = np.unique(x, return_inverse=True, return_counts=True)
    steps = []  # each flat step: its height, its samples, its places
    for height, count in zip(np.bincount(place, y) / counts, counts, strict=True):
        step = (height, count, 1)
        while steps and steps[-1][0] >= step[0]:
            before = steps.pop()
            total = before[1] + step[1]
            step = ((before[0] * before[1] + step[0] * step[1]) / total, total, before[2] + step[2])
        steps.append(step)
    heights = np.repeat([step[0] for step in steps], [step[2] for step in steps])
    line = line_table(x, y)
    inside = np.clip(LEVELS, x.min(), x.max())
    return np.interp(inside, places, heights) + (line[1] - line[0]) * (LEVELS - inside)


def same_table(x, y):
    return LEVELS


METHODS = {"gain and offset": line_table, "isotonic": isotonic_table, "unchanged": same_table}


def distances(table, x, y):
    return np.abs(np.interp(x, LEVELS, table) - y)


def left_out_error(method, x, y):
    """The mean distance of a sample from a table made without it, in at most 10 turns. None for one."""
    if len(x) < 2:
        return None
    turn = np.arange(len(x)) % 10
    errors = []
    for out in (turn == t for t in np.unique(turn)):
        errors.extend(distances(METHODS[method](x[~out], y[~out]), x[out], y[out]))
    return float(np.mean(errors))


def samples(camera, reference, used):
    """The used samples of each channel."""
    for i, channel in enumerate(CHANNELS):
        if not used[:, i].any():
            raise ValueError(
                f"No patch shows how {channel} changes: add one that is neither very dark nor very bright"
            )
    return [(camera[used[:, i], i], reference[used[:, i], i]) for i in range(3)]


def find_wrong(camera, reference, usable):
    """Find pairs far from the gain and offset line, on average over their channels."""
    wrong = np.zeros(len(camera), bool)
    if usable.any(axis=1).sum() < FEWEST_TO_CHOOSE:
        return wrong
    for _ in range(2):  # the second line is drawn without the pairs that bent the first one
        lines = [line_table(x, y) for x, y in samples(camera, reference, usable & ~wrong[:, None])]
        far = np.column_stack([distances(lines[i], camera[:, i], reference[:, i]) for i in range(3)])
        far = (far * usable).sum(axis=1) / np.maximum(usable.sum(axis=1), 1)
        wrong = far > max(FAR * np.median(far[usable.any(axis=1)]), FAR_LEVELS)
    return wrong


def can_be_judged(x, y):
    return len(x) >= FEWEST_TO_CHOOSE and both_vary(x, y)


def agreement_of(channels):
    """The correlation of the samples in the two cameras, in the channel where it is lowest, rounded down.

    Also return how many samples that channel has. A channel with too few samples, or with samples that are all
    alike in one camera, can not be judged and is left out. None when that is every channel.
    """
    found = [(np.corrcoef(x, y)[0, 1], len(x)) for x, y in channels if can_be_judged(x, y)]
    if not found:
        return None, 0
    lowest, count = min(found)
    return int(lowest * 100) / 100, count


def warning_for(agreement, poor):
    if agreement is None or agreement >= GOOD:
        return None
    if agreement >= poor:
        return (
            f"The patches agree only partly ({agreement:.2f}; good is {GOOD:.2f} or more). This match evens out "
            "brightness and contrast, without a curve. Remove pairs you are not sure of, and add patches on clean, "
            "evenly lit surfaces of one colour."
        )
    more = ""
    if agreement >= POOR:
        more = (
            f" More patches can help too: {POOR:.2f} is enough from {MANY}, without dropped or cut-off ones."
        )
    return (
        f"The patches do not agree ({agreement:.2f}; good is {GOOD:.2f} or more). No match was made: this camera "
        "keeps its own colours. Remove pairs you are not sure of, add patches on clean, evenly lit surfaces of one "
        f"colour, then match again.{more}"
    )


def methods_for(agreement, poor):
    """The methods to choose from."""
    if agreement is None or poor <= agreement < GOOD:
        return ["gain and offset"]
    return ["gain and offset", "isotonic"] if agreement >= GOOD else ["unchanged"]


def is_unchanged(fitted):
    """Say whether the camera kept its own colours, because its patches do not agree."""
    return "unchanged" in fitted["methods"]


def fit(camera, reference):
    """Fit tables from the average blue, green, red of each patch, as each of the two cameras shows it.

    The agreement of the patches says which methods are allowed. For each channel, the one with the smallest
    left-out error is used.
    """
    camera, reference = (np.reshape(seen, (-1, 3)).astype(float) for seen in (camera, reference))
    usable = ~cut_off(camera) & ~cut_off(reference)
    wrong = find_wrong(camera, reference, usable)
    used = usable & ~wrong[:, None]
    channels = samples(camera, reference, used)
    agreement, count = agreement_of(channels)
    poor = POOR if count >= MANY else POOR_WITH_FEW
    tables, methods, errors, ranges = [], [], [], []
    allowed = methods_for(agreement, poor)
    for x, y in channels:
        found = {name: left_out_error(name, x, y) for name in allowed}
        method = min(found, key=found.get) if can_be_judged(x, y) else allowed[0]
        tables.append(np.clip(np.round(METHODS[method](x, y)), 0, 255).astype(int).tolist())
        methods.append(method)
        errors.append(found[method])
        ranges.append([round(x.min()), round(x.max())])
    return {
        "channels": CHANNELS,
        "tables": tables,
        "methods": methods,
        "patches": int(used.any(axis=1).sum()),
        "dropped": np.flatnonzero(wrong).tolist(),
        "sampled_range": ranges,
        "agreement": agreement,
        "warning": warning_for(agreement, poor),
        "left_out_error": None if None in errors else round(float(np.mean(errors)), 1),
    }


def save(folder, camera, reference, fitted):
    """Write <camera>_colour.json and return its path."""
    path = Path(folder) / f"{camera}_colour.json"
    path.write_text(json.dumps({"camera": camera, "reference": reference, **fitted}) + "\n")
    return path


def load(path):
    return json.loads(Path(path).read_text())


def apply(picture, fitted):
    """Return a picture of the camera in the colours of the reference camera."""
    return cv2.LUT(picture, np.array(fitted["tables"], np.uint8).T.reshape(256, 1, 3))
