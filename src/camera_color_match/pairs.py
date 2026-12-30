"""The pictures of a folder, a person's answers about them, and the matches of its cameras.

A folder holds one folder of pictures per camera. Pictures are named from there, such as till/0012.jpg.

One camera is the reference. Every other camera is matched to its parent, which is the reference or a camera
matched before it. The answers files say which: entrance_hall_pairs.csv matches the hall to the entrance.
"""

import csv
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from camera_color_match.fit import apply, cut_off, fit, load, save

SIDES = ["left", "top", "right", "bottom"]
COLUMNS = ["reference_picture", "camera_picture", "answer"]
COLUMNS += [f"{which}_{side}" for which in ("reference", "camera") for side in SIDES]


def camera_of(picture):
    return picture.split("/")[0]


def read_pairs(folder, reference, camera):
    """Return the pairs of these two cameras that pairs.csv proposes, in its order. The file is optional."""
    path = Path(folder) / "pairs.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as file:  # spreadsheet programs put a mark in front
        return [pair for pair in csv.reader(file) if [camera_of(p) for p in pair] == [reference, camera]]


def write_answers(folder, reference, camera, answers):
    """Write a line per answer: the two pictures, same, different or unsure, and a rectangle in each."""
    with open(Path(folder) / f"{reference}_{camera}_pairs.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        for given in answers:
            sides = [side for rectangle in given["rectangles"] for side in rectangle]
            writer.writerow([*given["pictures"], given["answer"], *sides])


def read_answers(path):
    """Return the answers as they were written. An answer without rectangles has an empty list of them."""
    with open(path, newline="") as file:
        lines = [line for line in csv.reader(file) if any(line)][1:]
    answers = []
    for reference_picture, camera_picture, answer, *sides in lines:
        sides = [int(side) for side in sides if side]
        rectangles = [sides[:4], sides[4:]] if sides else []
        answers.append(
            {"pictures": [reference_picture, camera_picture], "answer": answer, "rectangles": rectangles}
        )
    return answers


@cache  # the screen asks for every patch again after each new one
def cut_out(path, rectangle):
    """The part of the picture inside left, top, right, bottom, as far as that lies in the picture."""
    picture = cv2.imread(str(path))
    if picture is None:
        raise ValueError(f"Cannot read the picture {path}")
    height, width = picture.shape[:2]
    left, right = sorted(min(max(side, 0), width) for side in rectangle[::2])
    top, bottom = sorted(min(max(side, 0), height) for side in rectangle[1::2])
    if left == right or top == bottom:
        raise ValueError(f"The rectangle {rectangle} holds no pixels of {path}")
    return picture[top:bottom, left:right].copy()  # a copy lets go of the whole picture


def average_colour(path, rectangle, corrected_by=None):
    """The average blue, green, red inside the rectangle.

    With the saved match of the camera, its corrected colours are averaged. A cut off channel stays as it is.
    """
    inside = cut_out(path, tuple(rectangle))
    colour = inside.mean(axis=(0, 1))
    if corrected_by:
        colour = np.where(cut_off(colour), colour, apply(inside, corrected_by).mean(axis=(0, 1)))
    return colour


def patches_of(answers):
    """The answers that count: "same", with a rectangle in both pictures."""
    return [given for given in answers if given["answer"] == "same" and given["rectangles"]]


def colours_of(folder, patches, parent_match=None):
    """Return the colours of the patches in the camera, and in the parent, corrected if it is matched."""
    seen, wanted = [], []
    for given in patches:
        parent_picture, picture = (Path(folder) / name for name in given["pictures"])
        parent_rectangle, rectangle = given["rectangles"]
        seen.append(average_colour(picture, rectangle))
        wanted.append(average_colour(parent_picture, parent_rectangle, parent_match))
    return seen, wanted


def fit_answers(folder, answers, parent_match=None):
    """Fit a camera to its parent. The result also holds what it was made from: patches and parent tables."""
    patches = patches_of(answers)
    fitted = fit(*colours_of(folder, patches, parent_match))
    fitted["dropped"] = [patches[i]["pictures"] for i in fitted["dropped"]]
    return fitted | {"patches_used": patches, "parent_tables": parent_match and parent_match["tables"]}


def read_tree(folder):
    """Return the parent and the answers of each camera that has answers, parents before their children."""
    tree = {}
    for path in sorted(Path(folder).glob("*_pairs.csv")):
        answers = read_answers(path)
        if not answers:
            continue
        parent, camera = (camera_of(picture) for picture in answers[0]["pictures"])
        if camera in tree:
            raise ValueError(
                f"{camera} is matched to {tree[camera][0]} and to {parent}: keep one of the files"
            )
        tree[camera] = parent, answers
    return {camera: tree[camera] for camera in sorted(tree, key=lambda camera: len(way_up(tree, camera)))}


def way_up(tree, camera):
    """Return the camera, its parent and so on, up to the reference."""
    way = [camera]
    while way[-1] in tree:
        parent = tree[way[-1]][0]
        if parent in way:
            raise ValueError(f"These cameras are matched in a circle: {', '.join(way)}")
        way.append(parent)
    return way


def two_references(tree):
    """Say which cameras end at which reference if there is more than one, or nothing."""
    groups = {}
    for camera in tree:
        groups.setdefault(way_up(tree, camera)[-1], []).append(camera)
    if len(groups) < 2:
        return ""
    names = " and ".join(f"{reference} (with {', '.join(cameras)})" for reference, cameras in groups.items())
    return f"There is more than one reference: {names}. Colours of these groups cannot be compared."


def patches_changed(match, answers):
    """Whether the patches are other ones than the saved match was made from."""
    return match["patches_used"] != patches_of(answers)


def read_match(folder, camera, parent):
    """Return the saved match of the camera, or nothing if there is none to this parent."""
    path = Path(folder) / f"{camera}_colour.json"
    match = load(path) if path.exists() else None
    return match if match and match["parent"] == parent else None


def read_matches(folder, tree):
    """Return the saved match of each camera that was made from its parent as the parent is now."""
    matches = {}
    for camera, (parent, _) in tree.items():
        match = read_match(folder, camera, parent)
        if not match or parent in tree and parent not in matches:
            continue
        parent_tables = matches[parent]["tables"] if parent in tree else None
        if (match["parent_tables"], match["reference"]) == (parent_tables, way_up(tree, camera)[-1]):
            matches[camera] = match
    return matches


def match_of_parent(tree, matches, parent):
    """Return the saved match of the parent, or nothing if the parent is a reference."""
    if parent in tree and parent not in matches:
        raise ValueError(f"{parent} is not matched yet: match {parent} first")
    return matches.get(parent)


def match_cameras(folder, again=None):
    """Match the cameras that have answers but no saved match. The others keep their files.

    With the name of a camera, match that one again, then every matched camera below it.
    Return the tree, the matches from before, and the new ones.
    """
    cut_out.cache_clear()  # a picture may have been replaced
    tree = read_tree(folder)
    if not tree:
        raise ValueError(f"No answers in {folder}: it needs a <parent>_<camera>_pairs.csv")
    before = read_matches(folder, tree)
    chosen = [camera for camera in tree if camera not in before]
    if again:
        if again not in tree:
            raise ValueError(f"{again} has no answers in {folder}")
        chosen = [again]
        for camera, (parent, _) in tree.items():
            if parent in chosen and read_match(folder, camera, parent):
                chosen.append(camera)
    new = {}
    for camera in chosen:
        parent, answers = tree[camera]
        try:
            fitted = fit_answers(folder, answers, match_of_parent(tree, before | new, parent))
        except ValueError as problem:
            raise ValueError(f"{camera}: {problem}") from None
        new[camera] = {"parent": parent, **fitted}
    for camera, match in new.items():
        save(folder, camera, way_up(tree, camera)[-1], match)
    return tree, before, new
