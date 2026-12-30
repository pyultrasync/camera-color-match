"""The demo, and the examples of the README."""

import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from camera_color_match import screen
from camera_color_match.demo import make_demo
from camera_color_match.fit import apply, load
from camera_color_match.pairs import match_cameras, read_pairs

README = (Path(__file__).parents[1] / "README.md").read_text()


def example(word):
    """The indented lines of the README example that holds this word."""
    [found] = [block for block in re.findall(r"(?:^(?: {4}.*)?\n)+", README, re.MULTILINE) if word in block]
    return re.sub("^ {4}", "", found, flags=re.MULTILINE)


def test_the_demo_opens_with_the_hall_matched_and_the_till_half_done(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(screen, "show", opened.append)
    monkeypatch.setattr(sys, "argv", ["colour", "demo"])
    monkeypatch.chdir(tmp_path)
    screen.main()
    cameras = opened[0].state()["cameras"]
    assert {name: (at["parent"], at["frozen"]) for name, at in cameras.items()} == {
        "entrance": (None, False),
        "hall": ("entrance", True),
        "till": ("hall", False),
    }
    till = opened[0].open_pairs("hall", "till", again=False)
    assert [bool(pair["answer"]) for pair in till["pairs"]] == [True] * 10 + [False] * 4
    assert till["report"]["dropped"] == [["hall/09.png", "till/04.png"]]

    match_cameras("colour-demo")
    screen.main()  # a second start keeps the work
    assert opened[1].state()["cameras"]["till"]["frozen"]


def test_the_demo_ends_with_the_till_close_to_the_entrance(tmp_path):
    make_demo(tmp_path / "shop")
    match_cameras(tmp_path / "shop")
    entrance, till = (cv2.imread(str(tmp_path / f"shop/{camera}/01.png")) for camera in ("entrance", "till"))
    after = apply(till, load(tmp_path / "shop/till_colour.json"))
    wall = np.s_[:20, :40]
    assert np.abs(after[wall].mean((0, 1)) - entrance[wall].mean((0, 1))).max() < 10


def test_the_readme_example_writes_pairs_from_embeddings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1)
    people = rng.normal(size=(70, 16))
    orders = {camera: rng.permutation(70) for camera in ("entrance", "hall", "till")}
    for camera, order in orders.items():
        Path("shop", camera).mkdir(parents=True)
        for i in range(70):
            Path(f"shop/{camera}/{i:03}.{'png' if i % 2 else 'JPG'}").touch()
        Path(f"shop/{camera}/notes.txt").touch()
        np.save(f"{camera}.npy", people[order] + rng.normal(0, 0.05, people.shape))
    code = example("np.load")
    assert '"entrance", "hall"' in code
    exec(code, {})  # noqa: S102
    exec(code.replace('"entrance", "hall"', '"hall", "till"'), {})  # noqa: S102
    for parent, camera in (("entrance", "hall"), ("hall", "till")):
        pairs = read_pairs("shop", parent, camera)
        assert len(pairs) == 60
        for one, other in pairs:
            assert orders[parent][int(Path(one).stem)] == orders[camera][int(Path(other).stem)]


def test_the_readme_example_leaves_no_file_when_the_pictures_are_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for camera in ("entrance", "hall"):
        Path("shop", camera).mkdir(parents=True)
        np.save(f"{camera}.npy", np.ones((3, 4)))
    with pytest.raises(IndexError):
        exec(example("np.load"), {})  # noqa: S102
    assert not Path("shop/pairs.csv").exists()


def test_the_readme_example_corrects_a_frame(tmp_path, monkeypatch):
    make_demo(tmp_path / "shop")
    monkeypatch.chdir(tmp_path / "shop")
    match_cameras(".")
    names = {"frame": cv2.imread("till/01.png")}
    exec(example("cv2.LUT"), names)  # noqa: S102
    assert np.array_equal(names["matched"], apply(names["frame"], load("till_colour.json")))
