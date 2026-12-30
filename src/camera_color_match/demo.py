"""Drawn people who walk past three invented cameras, with a part of the work already done.

The hall is matched to the entrance. The till has some answers, one of them wrong, and four pairs left to do.
"""

from pathlib import Path

import cv2
import numpy as np

from camera_color_match.pairs import match_cameras, write_answers

# How each camera shows blue, green and red: strength, curve and black level.
CAMERAS = {
    "entrance": ((1, 1, 1), (0.45, 0.45, 0.45), (0, 0, 0)),
    "hall": ((0.75, 0.9, 1.15), (0.6, 0.5, 0.45), (0.02, 0.02, 0.03)),
    "till": ((1.3, 0.8, 0.85), (0.4, 0.5, 0.55), (0.1, 0.04, 0.03)),
}
JACKETS = [  # blue, green, red, as shares of the light they send back
    (0.42, 0.16, 0.10),
    (0.10, 0.12, 0.35),
    (0.12, 0.30, 0.08),
    (0.45, 0.45, 0.45),
    (0.05, 0.04, 0.04),
    (0.55, 0.35, 0.12),
    (0.38, 0.50, 0.55),
    (0.30, 0.10, 0.25),
    (0.20, 0.10, 0.02),
    (0.50, 0.55, 0.40),
    (0.18, 0.18, 0.18),
    (0.15, 0.30, 0.60),
    (0.40, 0.45, 0.10),
    (0.70, 0.72, 0.70),
]
PATCH = [84, 104, 116, 144]  # on the jacket, wherever the person stands


def draw_person(jacket, shift):
    """One person in front of a wall, in linear light."""
    scene = np.full((260, 200, 3), 0.32)
    scene[190:] = 0.18  # the floor

    def draw(points, colour):
        cv2.fillPoly(scene, [np.array(points, np.int32) + [shift, 0]], colour)

    cv2.circle(scene, (100 + shift, 42), 20, (0.22, 0.33, 0.52), -1)
    draw(
        [(70, 150), (130, 150), (126, 245), (104, 245), (100, 175), (96, 245), (74, 245)], (0.09, 0.07, 0.06)
    )
    body = [(82, 66), (118, 66), (146, 84), (158, 150), (140, 154), (132, 112), (132, 160)]
    draw(body + [(200 - x, y) for x, y in reversed(body)], jacket)
    return scene


def draw_shop(folder):
    """Draw every person at every camera, with a little noise and not always in the same light."""
    rng = np.random.default_rng(8)
    for camera, (strength, curve, black) in CAMERAS.items():
        (folder / camera).mkdir(parents=True)
        for i, jacket in enumerate(JACKETS):
            light = draw_person(jacket, int(rng.integers(-8, 9))) * rng.uniform(0.95, 1.05)
            shown = np.array(black) + (1 - np.array(black)) * np.clip(light * strength, 0, 1) ** curve
            picture = 255 * shown + rng.normal(0, 1.5, shown.shape)
            cv2.imwrite(
                str(folder / camera / f"{i + 1:02}.png"), np.clip(np.round(picture), 0, 255).astype(np.uint8)
            )


def make_demo(folder):
    """Draw the pictures and answer the pairs of the hall and the first ones of the till."""
    folder = Path(folder)
    draw_shop(folder)
    people = [f"{i + 1:02}.png" for i in range(len(JACKETS))]
    pairs = {("entrance", "hall"): list(zip(people, people, strict=True))}
    pairs["hall", "till"] = list(zip(people, people, strict=True))
    pairs["hall", "till"][3] = "09.png", "04.png"  # answered "same" by mistake
    pairs["hall", "till"][11] = "01.png", "12.png"  # two different people, still to be answered
    with open(folder / "pairs.csv", "w") as file:
        for (parent, camera), names in pairs.items():
            file.writelines(f"{parent}/{one},{camera}/{other}\n" for one, other in names)
    for (parent, camera), done in ((("entrance", "hall"), 14), (("hall", "till"), 10)):
        answers = [
            {
                "pictures": [f"{parent}/{one}", f"{camera}/{other}"],
                "answer": "same",
                "rectangles": [PATCH, PATCH],
            }
            for one, other in pairs[parent, camera][:done]
        ]
        write_answers(folder, parent, camera, answers)
        if camera == "hall":
            match_cameras(folder)
