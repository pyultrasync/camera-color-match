import json
import sys

import numpy as np
import pytest
from invented import RECTANGLE, REFERENCE, colours, draw_pictures, new_camera, see, see_patches

from camera_color_match.fit import apply, load
from camera_color_match.pairs import (
    average_colour,
    match_cameras,
    read_answers,
    read_pairs,
    write_answers,
)
from camera_color_match.screen import main


def match(folder, reference, camera, shown, answers=None):
    """Draw the patches both cameras show, and answer "same" for each pair unless told otherwise."""
    pictures = zip(
        *(draw_pictures(folder, *side) for side in zip((reference, camera), shown, strict=True)), strict=True
    )
    answers = answers or ["same"] * len(shown[0])
    write_answers(
        folder,
        reference,
        camera,
        [
            {"pictures": list(pair), "answer": answer, "rectangles": [RECTANGLE, RECTANGLE]}
            for pair, answer in zip(pictures, answers, strict=True)
        ],
    )


LEVELS = np.repeat(np.linspace(20, 200, 8)[:, None], 3, axis=1)


@pytest.fixture
def colour(tmp_path, monkeypatch, capsys):
    """Run the command on the folder and return what it prints."""

    def run(*camera):
        monkeypatch.setattr(sys, "argv", ["colour", "fit", str(tmp_path), *camera])
        main()
        return capsys.readouterr().out

    return run


@pytest.fixture
def shop(tmp_path):
    """The hall is 30 levels darker than the entrance, and the till, matched to the hall, another 10."""
    match(tmp_path, "entrance", "hall", [LEVELS + 30, LEVELS])
    match(tmp_path, "hall", "till", [LEVELS, LEVELS - 10])
    return tmp_path


def files(folder):
    return {path.name: path.read_bytes() for path in folder.glob("*_colour.json")}


def test_the_command_writes_the_file_of_a_camera(tmp_path, colour):
    rng = np.random.default_rng(1)
    camera, things = new_camera(rng), colours(rng, 20)
    shown = [see_patches(rng, REFERENCE, things), see_patches(rng, camera, things)]
    shown[0][3] = 255 - shown[0][3]
    match(tmp_path, "till", "door", shown)
    printed = colour()

    saved = load(tmp_path / "door_colour.json")
    assert (saved["camera"], saved["reference"], saved["patches"]) == ("door", "till", 19)
    assert saved["dropped"] == [["till/03.png", "door/03.png"]]
    assert f"door: matched, to till, 19 patches, left-out error {saved['left_out_error']} levels" in printed
    assert "dropped as wrong: till/03.png and door/03.png" in printed

    others = colours(rng, 1000)
    now, wanted = np.round(see(camera, others)).astype(np.uint8), see(REFERENCE, others)
    after = np.abs(apply(now[None], saved)[0] - wanted).mean()
    assert after < np.abs(now - wanted).mean() / 2


def test_different_and_unsure_pairs_never_enter_the_fit(tmp_path):
    shown = [LEVELS + 30, LEVELS.copy()]
    answers = ["same", "different", "same", "unsure", "same", "same", "different", "same"]
    kept = [i for i, answer in enumerate(answers) if answer == "same"]
    for i in set(range(8)) - set(kept):
        shown[0][i] += 5  # too close to be dropped as wrong
    match(tmp_path, "till", "door", shown, answers)
    match_cameras(tmp_path)
    saved = load(tmp_path / "door_colour.json")
    assert saved["patches"] == len(kept)
    assert saved["dropped"] == []
    assert saved["left_out_error"] < 0.5
    assert saved["tables"][0][100] == pytest.approx(130, abs=1)


def test_a_child_is_matched_to_the_corrected_colours_of_its_parent(shop):
    match_cameras(shop)
    hall, till = load(shop / "hall_colour.json"), load(shop / "till_colour.json")
    assert (hall["parent"], hall["reference"]) == ("entrance", "entrance")
    assert (till["parent"], till["reference"]) == ("hall", "entrance")
    assert hall["tables"][0][100] == 130
    assert till["tables"][0][100] == 140


def test_a_child_of_a_child_comes_close_to_the_reference(tmp_path):
    rng = np.random.default_rng(1)
    hall, till = new_camera(rng), new_camera(rng)
    for parent, camera, first, second in (
        ("entrance", "hall", REFERENCE, hall),
        ("hall", "till", hall, till),
    ):
        things = colours(rng, 40)
        # Each match has its own pictures, so the hall's pictures of the first are not overwritten.
        shown = [see_patches(rng, first, things), see_patches(rng, second, things)]
        match(tmp_path, parent, camera, shown)
        match_cameras(tmp_path)
    others = colours(rng, 1000)
    now, wanted = np.round(see(till, others)).astype(np.uint8), see(REFERENCE, others)
    after = np.abs(apply(now[None], load(tmp_path / "till_colour.json"))[0] - wanted).mean()
    assert after < np.abs(now - wanted).mean() / 2


def test_a_child_of_a_camera_without_a_match_is_matched_to_its_own_colours(shop, colour):
    match(shop, "entrance", "hall", [LEVELS[[3, 6, 1, 4, 7, 0, 5, 2]], LEVELS])
    printed = colour()
    hall, till = load(shop / "hall_colour.json"), load(shop / "till_colour.json")
    assert hall["methods"] == ["unchanged"] * 3
    assert till["tables"][0][100] == 110
    assert "hall: no match made, to entrance, 8 patches" in printed
    assert f"  agreement {hall['agreement']:.2f}\n  {hall['warning']}\n" in printed
    assert "till: matched, to hall, 8 patches" in printed
    assert "hall: kept" in colour()


def test_a_file_saved_without_an_agreement_stays_and_its_children_are_matched(shop, colour):
    match_cameras(shop)
    path = shop / "hall_colour.json"
    older = load(path)
    del older["agreement"], older["warning"]
    older["tables"] = [[min(level + 25, 255) for level in range(256)]] * 3
    path.write_text(json.dumps(older) + "\n")
    (shop / "till_colour.json").unlink()
    before = path.read_bytes()
    assert "hall: kept" in colour()
    assert path.read_bytes() == before
    assert load(shop / "till_colour.json")["tables"][0][100] == 135


def test_a_channel_cut_off_in_the_parent_is_not_used(shop):
    draw_pictures(shop, "hall", [(255, 100, 0)])
    darker = {"tables": [[level // 2 + 20 for level in range(256)]] * 3}
    assert average_colour(shop / "hall/00.png", RECTANGLE, darker).tolist() == [255, 70, 0]


def test_a_matched_camera_keeps_its_file(shop, colour):
    colour()
    before = files(shop)
    match(shop, "till", "stairs", [LEVELS - 10, LEVELS - 15])
    printed = colour()
    assert "hall: kept" in printed and "till: kept" in printed and "stairs: matched, to till" in printed
    assert "changed" not in printed
    after = files(shop)
    assert load(shop / "stairs_colour.json")["tables"][0][100] == 145
    assert after.pop("stairs_colour.json")
    assert after == before


def test_changed_answers_are_only_used_on_request_and_reach_every_camera_below(shop, colour):
    match(shop, "entrance", "stairs", [LEVELS + 30, LEVELS])
    colour()
    before = files(shop)
    path = shop / "entrance_hall_pairs.csv"
    path.write_text(path.read_text().replace("same", "different", 1))
    printed = colour()
    assert f"its patches changed since. To use them: colour fit {shop} hall" in printed
    assert printed.count("patches changed") == 1
    assert files(shop) == before

    # The entrance shows everything 20 levels brighter now.
    draw_pictures(shop, "entrance", LEVELS + 50)
    till_before = load(shop / "till_colour.json")["tables"][0][100]
    printed = colour("hall")
    assert "hall: changed" in printed and "till: changed" in printed and "stairs: kept" in printed
    after = files(shop)
    assert after["stairs_colour.json"] == before["stairs_colour.json"]
    assert load(shop / "till_colour.json")["tables"][0][100] == till_before + 20
    assert "patches changed" not in colour()


def test_a_problem_below_leaves_every_file_as_it_was(shop, colour):
    colour()
    before = files(shop)
    draw_pictures(shop, "entrance", LEVELS + 50)
    path = shop / "hall_till_pairs.csv"
    path.write_text(path.read_text().replace("same", "different"))
    with pytest.raises(ValueError, match="till: No patch"):
        match_cameras(shop, "hall")
    assert files(shop) == before


def test_a_camera_can_not_be_matched_again_before_its_parent(shop):
    with pytest.raises(ValueError, match="till: hall is not matched yet"):
        match_cameras(shop, "till")
    with pytest.raises(ValueError, match="entrance has no answers"):
        match_cameras(shop, "entrance")


def test_a_second_reference_is_reported(shop, colour):
    assert "more than one reference" not in colour()
    match(shop, "gate", "yard", [LEVELS + 5, LEVELS])
    printed = colour()
    assert "more than one reference: entrance (with hall, till) and gate (with yard)" in printed
    assert "cannot be compared" in printed


def test_when_a_parent_moves_to_another_camera_its_children_follow(shop, colour):
    match(shop, "entrance", "stairs", [LEVELS + 30, LEVELS])
    colour()
    (shop / "entrance_hall_pairs.csv").unlink()
    match(shop, "stairs", "hall", [LEVELS - 10, LEVELS])
    printed = colour()
    assert "stairs: kept" in printed and "hall: matched, to stairs" in printed and "till: matched" in printed
    assert load(shop / "till_colour.json")["tables"][0][100] == 130


def test_a_circle_and_two_parents_are_refused(tmp_path):
    shown = [np.full((1, 3), 100), np.full((1, 3), 90)]
    match(tmp_path, "hall", "door", shown)
    match(tmp_path, "till", "door", shown)
    with pytest.raises(ValueError, match="door is matched to hall and to till"):
        match_cameras(tmp_path)
    (tmp_path / "till_door_pairs.csv").unlink()
    match(tmp_path, "door", "hall", shown)
    with pytest.raises(ValueError, match="matched in a circle: hall, door"):
        match_cameras(tmp_path)


def test_answers_are_read_back_as_written(tmp_path):
    answers = [
        {
            "pictures": ["till/1.jpg", "door/1.jpg"],
            "answer": "same",
            "rectangles": [[1, 2, 3, 4], [5, 6, 7, 8]],
        },
        {"pictures": ["till/2.jpg", "door/2.jpg"], "answer": "unsure", "rectangles": []},
    ]
    write_answers(tmp_path, "till", "door", answers)
    assert read_answers(tmp_path / "till_door_pairs.csv") == answers


def test_the_average_is_taken_inside_the_rectangle(tmp_path):
    draw_pictures(tmp_path, "door", [(10, 20, 30)])
    assert average_colour(tmp_path / "door/00.png", RECTANGLE).tolist() == [10, 20, 30]


def test_pairs_csv_gives_the_pairs_of_two_cameras_in_file_order(tmp_path):
    assert read_pairs(tmp_path, "till", "door") == []
    (tmp_path / "pairs.csv").write_text(
        "till/9.jpg,door/4.jpg\nhall/1.jpg,door/2.jpg\ntill/3.jpg,door/8.jpg\n"
    )
    assert read_pairs(tmp_path, "till", "door") == [
        ["till/9.jpg", "door/4.jpg"],
        ["till/3.jpg", "door/8.jpg"],
    ]


def test_the_command_says_what_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["colour", "fit", str(tmp_path)])
    with pytest.raises(SystemExit):
        main()
    assert "it needs a <parent>_<camera>_pairs.csv" in capsys.readouterr().err
    match(tmp_path, "till", "door", [np.full((1, 3), 100), np.full((1, 3), 90)], ["different"])
    with pytest.raises(SystemExit):
        main()
    assert "door: No patch shows how blue changes" in capsys.readouterr().err
    (tmp_path / "till" / "00.png").unlink()
    match_line = (tmp_path / "till_door_pairs.csv").read_text().replace("different", "same")
    (tmp_path / "till_door_pairs.csv").write_text(match_line)
    with pytest.raises(SystemExit):
        main()
    assert "Cannot read the picture" in capsys.readouterr().err


def test_a_file_left_over_from_an_earlier_match_is_never_used(tmp_path):
    match(tmp_path, "hall", "till", [LEVELS, LEVELS + 30])
    match_cameras(tmp_path)
    (tmp_path / "hall_till_pairs.csv").unlink()
    match(tmp_path, "till", "hall", [LEVELS + 30, LEVELS])
    match_cameras(tmp_path)
    saved = load(tmp_path / "hall_colour.json")
    assert saved["reference"] == "till"
    assert saved["tables"][0][100] == 130


def test_a_file_made_from_an_older_match_of_its_parent_is_not_kept(shop, colour):
    colour()
    path = shop / "hall_till_pairs.csv"
    answers = path.read_text()
    path.unlink()
    draw_pictures(shop, "entrance", LEVELS + 50)
    colour("hall")
    path.write_text(answers)
    assert "till: matched" in colour()
    assert load(shop / "till_colour.json")["tables"][0][100] == 160


def test_a_camera_moved_below_an_unmatched_one_does_not_stop_a_rematch(shop, colour):
    colour()
    (shop / "hall_till_pairs.csv").unlink()
    match(shop, "hall", "mid", [LEVELS, LEVELS - 5])
    match(shop, "mid", "till", [LEVELS - 5, LEVELS - 10])
    printed = colour("hall")
    assert "hall: changed" in printed
    assert "mid: not matched yet" in printed and "till: not matched yet" in printed
    assert "till: matched, to mid" in colour()


def test_sides_in_the_wrong_order_or_past_the_edge_give_the_same_patch(tmp_path):
    draw_pictures(tmp_path, "door", [(10, 20, 30)])
    picture = tmp_path / "door/00.png"
    left, top, right, bottom = RECTANGLE
    assert average_colour(picture, (right, bottom, left, top)).tolist() == [10, 20, 30]
    assert (
        average_colour(picture, (-30, -5, 40, 30)).tolist()
        == average_colour(picture, (0, 0, 40, 30)).tolist()
    )


@pytest.mark.parametrize("rectangle", [(90, 10, 120, 50), (20, 10, 20, 50)])
def test_a_rectangle_without_pixels_is_refused(tmp_path, rectangle):
    draw_pictures(tmp_path, "door", [(10, 20, 30)])
    with pytest.raises(ValueError, match="no pixels of .*00.png"):
        average_colour(tmp_path / "door/00.png", rectangle)


def test_files_from_a_spreadsheet_are_read(tmp_path):
    lines = "till/9.jpg,door/4.jpg\n\n,\ntill/3.jpg,door/8.jpg\n"
    (tmp_path / "pairs.csv").write_text(lines, encoding="utf-8-sig")
    assert read_pairs(tmp_path, "till", "door") == [
        ["till/9.jpg", "door/4.jpg"],
        ["till/3.jpg", "door/8.jpg"],
    ]
    write_answers(tmp_path, "till", "door", [])
    with open(tmp_path / "till_door_pairs.csv", "a") as file:
        file.write("\n,,,,,,,,,,\ntill/9.jpg,door/4.jpg,unsure,,,,,,,,\n")
    assert [given["answer"] for given in read_answers(tmp_path / "till_door_pairs.csv")] == ["unsure"]
