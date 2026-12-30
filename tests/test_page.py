"""Use the page the way a person does, in a headless Chrome."""

import json
import threading
from contextlib import contextmanager
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest
from invented import RECTANGLE, REFERENCE, colours, draw_pictures, new_camera, see
from playwright.sync_api import expect, sync_playwright

from camera_color_match.demo import make_demo
from camera_color_match.fit import load
from camera_color_match.pairs import cut_out, match_cameras, read_answers, write_answers
from camera_color_match.screen import Screen, make_server


@pytest.fixture
def shop(tmp_path):
    """Nine things seen by the till and the door, and the first three proposed as pairs."""
    rng = np.random.default_rng(3)
    door, things = new_camera(rng), 0.6 * colours(rng, 9) + 0.03  # nothing cut off
    draw_pictures(tmp_path, "door", see(door, things))
    draw_pictures(tmp_path, "till", see(REFERENCE, things))
    (tmp_path / "pairs.csv").write_text("".join(f"till/0{i}.png,door/0{i}.png\n" for i in range(3)))
    return tmp_path


@contextmanager
def opened(shop, width=1280, camera="door", parent="till"):
    """The page with this camera on screen. The till is the reference."""
    with make_server(Screen(shop)) as server, sync_playwright() as playwright:
        threading.Thread(target=server.serve_forever).start()
        try:
            page = playwright.chromium.launch(channel="chrome").new_page(
                viewport={"width": width, "height": 800}
            )
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.locator("#reference option").first.wait_for(state="attached")
            if page.locator("#reference").is_enabled():
                page.locator("#reference").select_option("till")
            node(page, camera).click()
            if page.locator("#parent").is_enabled():
                page.locator("#parent").select_option(parent)
            page.wait_for_function(f"current?.join() === '{parent},{camera}'")
            yield page
        finally:
            server.shutdown()


def node(page, camera):
    """The camera in the drawing of the tree."""
    return page.locator(".node").filter(has_text=f"{camera}: ")


def matched(reference, camera, count, wrong=None):
    """The first pairs answered "same" with a patch in each. In a wrong one the reference differs."""
    return [
        {
            "pictures": [f"{reference}/0{(i + 4) % 9 if i == wrong else i}.png", f"{camera}/0{i}.png"],
            "answer": "same",
            "rectangles": [RECTANGLE, RECTANGLE],
        }
        for i in range(count)
    ]


def drag(page, side):
    """Drag over the middle of the drawn patch."""
    page.wait_for_function("shown[0] && shown[1]")
    canvas = page.locator(f"#side-{side}")
    canvas.scroll_into_view_if_needed()
    box = canvas.bounding_box()
    scale, left, top = page.evaluate(f"[places[{side}].scale, places[{side}].left, places[{side}].top]")
    corners = [
        (box["x"] + 3 + left + x * scale, box["y"] + 3 + top + y * scale) for x, y in ((25, 15), (55, 45))
    ]
    page.mouse.move(*corners[0])
    page.mouse.down()
    page.mouse.move(*corners[1], steps=4)
    page.mouse.up()


@pytest.mark.parametrize("width", [1280, 375])
def test_answer_three_pairs_mark_patches_save_and_find_them_after_reopening(shop, width):
    with opened(shop, width) as page:
        following = page.locator("#next")
        expect(following).to_have_text("Pair 1 of 3. Do both pictures show the same thing?")
        expect(page.locator("#save")).to_be_disabled()
        page.get_by_role("button", name="Same", exact=True).click()
        expect(following).to_contain_text("Drag a rectangle over the same surface")
        drag(page, 0)
        expect(following).to_contain_text("Now the same surface in the door picture")
        drag(page, 1)
        expect(page.locator("#count")).to_have_text("1 patch")
        expect(page.locator("#more")).to_contain_text("About 39 more are worth adding")
        expect(page.locator("#error")).to_have_text("The error shows from the second patch.")
        page.get_by_role("button", name="Next pair").click()
        page.get_by_role("button", name="Different", exact=True).click()
        expect(following).to_contain_text("Pair 3 of 3")
        page.get_by_role("button", name="Same", exact=True).click()
        drag(page, 0)
        drag(page, 1)
        expect(page.locator("#error")).to_contain_text("Left-out error: ")
        expect(page.locator("#curves svg")).to_have_count(3)
        assert page.evaluate("document.documentElement.scrollWidth") == width
        page.locator("#save").click()
        expect(page.locator("#message")).to_contain_text("Saved door_colour.json")
        expect(node(page, "door")).to_have_text("door: matched and frozen, 1 step")
        assert page.evaluate("document.documentElement.scrollWidth") == width

    answers = read_answers(shop / "till_door_pairs.csv")
    assert [given["answer"] for given in answers] == ["same", "different", "same"]
    # A screen pixel covers less than one picture pixel here.
    assert np.abs(np.subtract(answers[0]["rectangles"], [25, 15, 55, 45])).max() <= 1
    assert load(shop / "door_colour.json")["patches"] == 2

    with opened(shop, width) as page:
        expect(page.locator("#count")).to_have_text("2 patches")
        labels = page.locator("#chips button").evaluate_all("all => all.map(b => b.ariaLabel)")
        assert labels == ["Pair 1, has a patch", "Pair 2, different", "Pair 3, has a patch"]
        expect(page.locator("#error")).to_contain_text("Left-out error: ")


def test_the_picture_after_the_correction_follows_the_tables(shop):
    write_answers(shop, "till", "door", matched("till", "door", 3))
    with opened(shop) as page:
        page.wait_for_function("shown[0] && !byId('result').hidden")
        middle = """id => { const {width, height} = byId(id), pen = byId(id).getContext('2d');
            return [...pen.getImageData(width / 2, height / 2, 1, 1).data].slice(0, 3); }"""
        before, after = page.evaluate(middle, "before"), page.evaluate(middle, "after")
        tables = page.evaluate("report.tables")
        assert before == cv2.imread(str(shop / "door/02.png"))[30, 40, ::-1].tolist()
        assert after == [tables[2][before[0]], tables[1][before[1]], tables[0][before[2]]]
        # Another patch changes the picture at once.
        page.locator("#picking").evaluate("one => one.open = true")
        page.locator("#strip-0 button").nth(7).click()
        page.locator("#strip-1 button").nth(7).click()
        expect(page.locator("#next")).to_contain_text("Pair 4 of 4")
        page.get_by_role("button", name="Same", exact=True).click()
        drag(page, 0)
        drag(page, 1)
        expect(page.locator("#count")).to_have_text("4 patches")
        page.evaluate("saved")
        assert page.evaluate("report.tables") != tables
    assert read_answers(shop / "till_door_pairs.csv")[3]["pictures"] == ["till/07.png", "door/07.png"]


def test_a_patch_with_a_cut_off_channel_is_named_next_to_the_error(shop):
    write_answers(shop, "till", "door", matched("till", "door", 9))
    with opened(shop) as page:
        expect(page.locator("#error")).to_contain_text("Left-out error: ")
        expect(page.locator("#cut")).to_be_hidden()
    picture = cv2.imread(str(shop / "door/02.png"))
    picture[:, :, 2] = 255
    cv2.imwrite(str(shop / "door/02.png"), picture)
    cut_out.cache_clear()
    with opened(shop) as page:
        expect(page.locator("#cut")).to_have_text(
            "Colours the camera cut to white or black are not counted, so the real difference can be larger."
        )


def test_a_wrong_pair_is_shown_in_yellow(shop):
    write_answers(shop, "till", "door", matched("till", "door", 9, wrong=1))
    with opened(shop) as page:
        expect(page.locator("#dropped")).to_contain_text("in yellow: pair 2.")
        chip = page.get_by_role("button", name="Pair 2, dropped as wrong")
        expect(chip).to_have_css("background-color", "rgb(255, 210, 31)")
        expect(page.locator("#curves circle[fill='#ffd21f']")).to_have_count(3)


def answer_with_doubtful_pairs(shop, amount):
    """Nine pairs on surfaces whose light and tint differ from one camera to the other."""
    rng = np.random.default_rng(3)
    door, things = new_camera(rng), 0.6 * colours(rng, 9) + 0.03
    seen = things * rng.lognormal(0, amount, (9, 1)) * rng.lognormal(0, amount / 2, (9, 3))
    draw_pictures(shop, "door", see(door, seen))
    write_answers(shop, "till", "door", matched("till", "door", 9))


def test_a_camera_whose_patches_agree_partly_is_matched_with_a_warning(shop):
    answer_with_doubtful_pairs(shop, 0.3)
    with opened(shop) as page:
        expect(page.locator("#advice")).to_contain_text("The patches agree only partly (0.")
        expect(page.locator("#agreement")).to_contain_text("Agreement: 0.")
        expect(page.locator("#after")).to_be_visible()
        page.locator("#save").click()
        expect(node(page, "door")).to_have_text("door: matched and frozen, 1 step, patches agree only partly")
        expect(node(page, "door")).to_have_css("background-color", "rgb(255, 210, 31)")


def test_a_camera_whose_patches_do_not_agree_looks_unmatched(shop):
    answer_with_doubtful_pairs(shop, 1.5)
    with opened(shop) as page:
        expect(page.locator("#advice")).to_contain_text("No match was made")
        expect(page.locator("#before-name")).to_have_text("door, not corrected")
        expect(page.locator("#after")).to_be_hidden()
        expect(page.locator("#curves-title")).to_have_text("No colour is changed")
        expect(page.locator("#error")).to_contain_text("Without a match, a patch is typically")
        page.locator("#save").click()
        expect(page.locator("#message")).to_have_text(
            "Saved door_colour.json. No match was made: door keeps its own colours."
        )
        expect(node(page, "door")).to_have_text("door: no match made, 1 step")
    write_answers(shop, "door", "hall", matched("door", "hall", 5))
    draw_pictures(shop, "hall", see(REFERENCE, 0.6 * colours(np.random.default_rng(4), 9) + 0.03))
    with opened(shop, camera="hall", parent="door") as page:
        expect(page.locator("#wanted-name")).to_have_text("door, in its own colours")
        expect(page.locator("#steps")).to_contain_text("leads only as far as door.")


def test_the_demo_shows_its_agreement_and_no_warning(tmp_path):
    make_demo(tmp_path / "demo")
    with opened(tmp_path / "demo", camera="till", parent="hall") as page:
        expect(page.locator("#agreement")).to_contain_text("Agreement: 0.9")
        expect(page.locator("#advice")).to_be_hidden()
        expect(page.locator(".node.frozen")).to_have_count(1)
        expect(page.locator(".node.warned")).to_have_count(0)


@pytest.fixture
def mall(shop):
    """The door is matched to the till. The hall and the yard show the same things and are not matched yet."""
    write_answers(shop, "till", "door", matched("till", "door", 9))
    match_cameras(shop)
    rng = np.random.default_rng(3)  # as in the shop: first the camera, then the things
    new_camera(rng)
    things = 0.6 * colours(rng, 9) + 0.03
    for seed, camera in enumerate(("hall", "yard")):
        draw_pictures(shop, camera, see(new_camera(np.random.default_rng(seed)), things))
    return shop


def test_the_parent_is_asked_for_and_only_matched_cameras_are_offered(mall):
    with opened(mall, camera="hall", parent="door") as page:
        node(page, "yard").click()
        expect(page.locator("#next")).to_have_text("Choose the camera that yard is matched to.")
        expect(page.locator("#work")).to_be_hidden()
        assert page.locator("#parent option").all_text_contents() == ["Choose", "door", "till"]


def test_go_on_from_a_matched_camera_to_the_next_one(mall):
    write_answers(mall, "door", "hall", matched("door", "hall", 5))
    before = (mall / "door_colour.json").read_bytes()
    with opened(mall, camera="hall", parent="door") as page:
        expect(page.locator("#steps")).to_contain_text("covers only the step from hall to door")
        expect(page.locator("#wanted-name")).to_have_text("door, corrected")
        page.locator("#save").click()
        expect(node(page, "hall")).to_have_text("hall: matched and frozen, 2 steps")
        page.locator("#following").get_by_role("button", name="yard").click()
        page.wait_for_function("current?.join() === 'hall,yard'")
    assert (mall / "door_colour.json").read_bytes() == before
    assert load(mall / "hall_colour.json")["reference"] == "till"


def test_a_frozen_camera_is_read_only_until_it_is_matched_again(mall):
    write_answers(mall, "door", "hall", matched("door", "hall", 5))
    match_cameras(mall)
    before = (mall / "hall_colour.json").read_bytes()
    with opened(mall) as page:
        expect(page.locator("#frozen-note")).to_have_text("door is matched and frozen.")
        expect(page.locator("#below")).to_have_text("This also changes: hall.")
        expect(page.locator("#answers")).to_be_hidden()
        expect(page.locator("#save")).to_be_hidden()
        answers = (mall / "till_door_pairs.csv").read_bytes()
        drag(page, 0)
        page.evaluate("saved")
        assert (mall / "till_door_pairs.csv").read_bytes() == answers

        page.get_by_role("button", name="Match again").click()
        page.wait_for_function("current && unlocked")
        page.get_by_role("button", name="Pair 2, has a patch").click()
        page.get_by_role("button", name="Different", exact=True).click()
        expect(page.locator("#frozen-note")).to_contain_text("There are answers that are not saved into it.")
        assert (mall / "hall_colour.json").read_bytes() == before
        page.locator("#save").click()
        expect(page.locator("#message")).to_contain_text("Also matched again: hall.")
        expect(page.locator("#frozen-note")).to_have_text("door is matched and frozen.")
    assert load(mall / "door_colour.json")["patches"] == 8
    assert (mall / "hall_colour.json").read_bytes() != before


def test_a_frozen_camera_shows_its_saved_match_and_not_later_answers(mall):
    with opened(mall) as page:
        page.get_by_role("button", name="Match again").click()
        page.wait_for_function("current && unlocked")
        for pair in (1, 3, 5, 7):
            page.get_by_role("button", name=f"Pair {pair}, has a patch").click()
            page.get_by_role("button", name="Different", exact=True).click()
        expect(page.locator("#count")).to_have_text("5 patches")
        page.evaluate("saved")
        assert page.evaluate("report.patches") == 5

        node(page, "hall").click()
        node(page, "door").click()
        page.wait_for_function("current?.join() === 'till,door'")
        assert page.evaluate("report.tables") == load(mall / "door_colour.json")["tables"]
        expect(page.locator("#count")).to_have_text("9 patches")
        expect(page.locator("#curves circle")).to_have_count(27)
        expect(page.locator("#frozen-note")).to_contain_text("There are answers that are not saved into it.")


def test_a_second_reference_is_reported_and_can_be_matched(mall):
    write_answers(mall, "hall", "yard", matched("hall", "yard", 5))
    match_cameras(mall)
    with opened(mall) as page:
        expect(page.locator("#warning")).to_contain_text("more than one reference")
        expect(node(page, "hall")).to_have_text("hall: another reference")
        node(page, "hall").click()
        assert page.locator("#parent option").all_text_contents() == ["Choose", "door", "till"]


def test_a_circle_is_reported(shop):
    write_answers(shop, "till", "door", matched("till", "door", 5))
    write_answers(shop, "door", "till", matched("door", "till", 5))
    with make_server(Screen(shop)) as server, sync_playwright() as playwright:
        threading.Thread(target=server.serve_forever).start()
        try:
            page = playwright.chromium.launch(channel="chrome").new_page()
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            expect(page.locator("#message")).to_contain_text("matched in a circle")
        finally:
            server.shutdown()


def test_changing_same_to_different_takes_the_pair_out_of_the_fit(shop):
    write_answers(shop, "till", "door", matched("till", "door", 3))
    with opened(shop) as page:
        expect(page.locator("#count")).to_have_text("3 patches")
        page.get_by_role("button", name="Pair 2, has a patch").click()
        page.get_by_role("button", name="Different", exact=True).click()
        expect(page.locator("#count")).to_have_text("2 patches")
        page.evaluate("saved")
        assert page.evaluate("report.patches") == 2
    answers = read_answers(shop / "till_door_pairs.csv")
    assert [given["answer"] for given in answers] == ["same", "different", "same"]
    assert answers[1]["rectangles"] == []


def test_other_sites_and_other_files_are_refused(shop):
    (shop / "private.txt").write_text("private")
    with make_server(Screen(shop)) as server:
        threading.Thread(target=server.serve_forever).start()
        here = f"http://127.0.0.1:{server.server_port}"
        try:
            assert urlopen(f"{here}/picture/till/00.png").read() == (shop / "till/00.png").read_bytes()
            with pytest.raises(HTTPError, match="500"):
                urlopen(f"{here}/picture/till/..%2Fprivate.txt")
            with pytest.raises(HTTPError, match="403"):
                urlopen(Request(f"{here}/state", headers={"Origin": "http://example.com"}))
            for names in (("../outside", "door"), ("till", "../outside")):
                given = json.dumps({"parent": names[0], "camera": names[1], "answers": []}).encode()
                with pytest.raises(HTTPError, match="500"):
                    urlopen(f"{here}/answers", given)
            draw_pictures(shop.parent, "outside", [(10, 20, 30)])
            for name in ("../outside/00.png", "till/../../outside/00.png", "outside/00.png"):
                pair = {"pictures": [name, "door/00.png"], "answer": "same", "rectangles": [RECTANGLE] * 2}
                given = json.dumps({"parent": "till", "camera": "door", "answers": [pair]}).encode()
                with pytest.raises(HTTPError, match="500"):
                    urlopen(f"{here}/answers", given)
            assert not list(shop.parent.glob("*_pairs.csv")) and not list(shop.glob("*_pairs.csv"))
        finally:
            server.shutdown()


def test_a_folder_with_one_camera_is_refused(tmp_path):
    draw_pictures(tmp_path, "door", [(10, 20, 30)])
    with pytest.raises(ValueError, match="for each of two cameras"):
        Screen(tmp_path)
