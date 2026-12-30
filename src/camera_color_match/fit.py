"""Turn the colours of matched patches into three tables that map one camera's colours to another's."""

import json
from pathlib import Path

import cv2
import numpy as np

CHANNELS = ["blue", "green", "red"]  # the order OpenCV reads pictures in
LEVELS = np.arange(256)
FEWEST_TO_CHOOSE = 5  # patches; with fewer, gain and offset is used and no pair is dropped
# A wrong pair is this many times further from the line than the typical pair, and at least FAR_LEVELS away.
FAR = 4
FAR_LEVELS = 10


def cut_off(colours):
    """A channel close to 0 or 255 is cut off there, so its true value is unknown."""
    return (colours <= 1) | (colours >= 254)


def line_table(x, y):
    """Gain and offset. Only an offset when the samples do not show a rising line."""
    away = x - x.mean()
    gain = away @ (y - y.mean()) / (away @ away) if np.ptp(x) >= 1 else 0
    if gain <= 0:
        gain = 1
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


METHODS = {"gain and offset": line_table, "isotonic": isotonic_table}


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


def fit(camera, reference):
    """Fit tables from the average blue, green, red of each patch, as each of the two cameras shows it.

    For each channel, gain and offset or isotonic is used, whichever has the smaller left-out error.
    """
    camera, reference = (np.reshape(seen, (-1, 3)).astype(float) for seen in (camera, reference))
    usable = ~cut_off(camera) & ~cut_off(reference)
    wrong = find_wrong(camera, reference, usable)
    used = usable & ~wrong[:, None]
    tables, methods, errors, ranges = [], [], [], []
    for x, y in samples(camera, reference, used):
        found = {name: left_out_error(name, x, y) for name in METHODS}
        method = min(found, key=found.get) if len(x) >= FEWEST_TO_CHOOSE else "gain and offset"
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
