"""Invented cameras that see known colours, each with its own curve, gain, black level and channel mixing."""

import cv2
import numpy as np

RECTANGLE = [20, 10, 60, 50]  # left, top, right, bottom


def colours(rng, count):
    """Linear-light colours: grey mixed with a random tint, some bright enough to be cut off."""
    level = rng.uniform(0.02, 1, (count, 1))
    tint = rng.dirichlet([1, 1, 1], count) * 3
    share = rng.uniform(0, 0.8, (count, 1))
    return level * ((1 - share) + share * tint)


def new_camera(rng):
    leak = rng.uniform(-0.05, 0.05, (3, 3))
    np.fill_diagonal(leak, 0)
    return {
        "mixing": np.eye(3) + leak - np.diag(leak.sum(axis=1)),  # grey stays grey
        "gain": rng.uniform(0.7, 1.3, 3),
        "power": rng.uniform(0.45, 0.65, 3),
        "contrast": rng.uniform(0.2, 0.5, 3),
        "black": rng.uniform(0, 0.04, 3),
    }


REFERENCE = {"mixing": np.eye(3), "gain": 1, "power": np.array([0.42, 0.45, 0.48]), "contrast": 0, "black": 0}


def see(camera, linear):
    """What the camera shows of linear-light colours, 0 to 255."""
    light = np.clip(linear @ camera["mixing"].T * camera["gain"], 0, 1) ** camera["power"]
    light += camera["contrast"] * (3 * light**2 - 2 * light**3 - light)
    return 255 * (camera["black"] + (1 - camera["black"]) * light)


def see_patches(rng, camera, linear):
    """The same patches with up to 15% more or less light on each, and noise."""
    light = rng.uniform(0.85, 1.15, (len(linear), 1))
    return np.clip(see(camera, linear * light) + rng.normal(0, 1, linear.shape), 0, 255)


def draw_pictures(folder, camera, seen):
    """Save one picture per colour, with the colour inside RECTANGLE, and return their names."""
    (folder / camera).mkdir(exist_ok=True)
    names = [f"{camera}/{i:02}.png" for i in range(len(seen))]
    left, top, right, bottom = RECTANGLE
    for name, colour in zip(names, seen, strict=True):
        picture = np.full((60, 80, 3), 128, np.uint8)
        picture[top:bottom, left:right] = np.round(colour)
        cv2.imwrite(str(folder / name), picture)
    return names
