import csv
import json
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
import pytest
from invented import REFERENCE, colours, new_camera, see, see_patches

from camera_color_match.fit import LEVELS, apply, cut_off, fit, load, save


def error(seen, wanted, fitted=None):
    """The mean difference in levels, after the fitted tables if they are given."""
    if fitted:
        seen = np.column_stack([np.interp(seen[:, i], LEVELS, fitted["tables"][i]) for i in range(3)])
    return np.abs(seen - wanted).mean()


def patches(rng, wrong):
    """40 patches in a new camera and in the reference, which shows other things in the first few."""
    camera, things = new_camera(rng), colours(rng, 40)
    seen, right = see_patches(rng, camera, things), see_patches(rng, REFERENCE, things)
    given = right.copy()
    given[:wrong] = see_patches(rng, REFERENCE, colours(rng, wrong))
    return camera, seen, right, given


def greys(levels):
    return np.repeat(np.array(levels, float)[:, None], 3, axis=1)


def test_40_patches_with_4_wrong_pairs_more_than_halve_the_error_on_other_colours():
    rng = np.random.default_rng(1)
    before, after = [], []
    for _ in range(50):
        camera, seen, _, given = patches(rng, wrong=4)
        others = colours(rng, 1000)
        now, wanted = see(camera, others), see(REFERENCE, others)
        before.append(error(now, wanted))
        after.append(error(now, wanted, fit(seen, given)))
    assert np.mean(before) == pytest.approx(17.1, abs=0.1)
    assert np.mean(after) == pytest.approx(4.7, abs=0.1)


def read_chart(photo):
    """The 140 colours of a chart as 11 compact photo cameras show them in this kind of photo."""
    with open(Path(__file__).with_name("chart_colours.csv"), newline="") as file:
        rows = [
            [float(row[channel]) for channel in ("blue", "green", "red")]
            for row in csv.DictReader(file)
            if row["photo"] == photo
        ]
    return np.reshape(rows, (11, 140, 3))


# The README states the difference before and after. The left-out error shown to the user leaves out cut off
# channels, so it is too low for the brighter photos.
@pytest.mark.parametrize(
    ("photo", "stated_before", "stated_after", "shown"),
    [
        ("same light", 16.2, 7.7, 7.1),
        ("daylight, one stop darker", 37.9, 8.8, 8.5),
        ("one stop brighter", 42.1, 12.2, 8.4),
    ],
)
def test_on_photo_cameras_40_patches_bring_the_other_100_closer(photo, stated_before, stated_after, shown):
    cameras, references = read_chart(photo), read_chart("same light")
    rng = np.random.default_rng(1)
    before, after, predicted = [], [], []
    for i, j in permutations(range(11), 2):
        camera, reference = cameras[i], references[j]
        order = rng.permutation(140)
        known, others = order[:40], order[40:]
        fitted = fit(camera[known], reference[known])
        before.append(error(camera[others], reference[others]))
        after.append(error(camera[others], reference[others], fitted))
        predicted.append(fitted["left_out_error"])
    assert np.median(before) == pytest.approx(stated_before, abs=0.1)
    assert np.median(after) == pytest.approx(stated_after, abs=0.1)
    assert np.median(predicted) == pytest.approx(shown, abs=0.1)


def test_on_photo_cameras_each_step_from_the_reference_adds_some_error():
    cameras = read_chart("same light")
    rng = np.random.default_rng(1)
    before, after = [], [[], [], []]
    for _ in range(300):
        order = rng.permutation(140)
        others, known = order[:40], order[40:]
        way = cameras[rng.choice(11, 4, replace=False)]
        corrected = way[0]
        for camera, errors in zip(way[1:], after, strict=True):
            patches = rng.choice(known, 40, replace=False)
            fitted = fit(camera[patches], corrected[patches])
            corrected = np.column_stack(
                [np.interp(camera[:, i], LEVELS, fitted["tables"][i]) for i in range(3)]
            )
            before.append(error(camera[others], way[0][others]))
            errors.append(np.abs(corrected[others] - way[0][others]).mean())
    assert np.median(before) == pytest.approx(16, abs=0.5)
    # The README states the last two, from 1500 draws.
    assert np.median(after, axis=1) == pytest.approx([7.6, 8.3, 8.6], abs=0.2)


def test_wrong_pairs_are_dropped():
    rng = np.random.default_rng(1)
    clearly_wrong, dropped, good_dropped = 0, 0, 0
    for _ in range(50):
        _, seen, right, given = patches(rng, wrong=4)
        clear = np.flatnonzero(np.abs(given - right).mean(axis=1) > 40)
        found = fit(seen, given)["dropped"]
        clearly_wrong += len(clear)
        dropped += len(set(clear) & set(found))
        good_dropped += sum(pair >= 4 for pair in found)
    assert dropped > 0.85 * clearly_wrong
    assert good_dropped < 0.01 * 50 * 36


def test_without_wrong_pairs_nearly_all_pairs_are_kept():
    rng = np.random.default_rng(1)
    counts = []
    for _ in range(50):
        _, seen, right, _ = patches(rng, wrong=0)
        counts.append(len(fit(seen, right)["dropped"]))
    assert sum(counts) <= 0.01 * 50 * 40


def test_the_better_method_is_picked_for_each_channel():
    camera = greys(np.linspace(10, 240, 24))
    reference = 0.8 * camera + 20
    reference[:, 2] = 20 + 220 * (camera[:, 2] / 255) ** 2
    fitted = fit(camera, reference)
    assert fitted["methods"] == ["gain and offset", "gain and offset", "isotonic"]
    assert fitted["dropped"] == []
    assert fitted["patches"] == 24
    assert fitted["sampled_range"] == [[10, 240]] * 3
    assert fitted["left_out_error"] < 1


def test_outside_the_samples_an_isotonic_table_runs_parallel_to_the_line():
    camera = greys(np.linspace(100, 150, 20))
    reference = np.where(camera < 125, 110.0, 140.0) + (camera - 125) / 2
    fitted = fit(camera, reference)
    assert fitted["methods"] == ["isotonic"] * 3
    slope = reference.std() / camera.std()
    table = fitted["tables"][0]
    assert table[160] - table[150] == pytest.approx(10 * slope, abs=1)
    assert table[100] - table[90] == pytest.approx(10 * slope, abs=1)


def disagreeing(rng, amount):
    """40 patches whose light and tint differ from one camera to the other, as on people seen from two sides."""
    camera, things = new_camera(rng), 0.6 * colours(rng, 40)
    seen, given = (
        see(one, things * rng.lognormal(0, amount, (40, 1)) * rng.lognormal(0, amount / 2, (40, 3)))
        for one in (camera, REFERENCE)
    )
    return seen, given


def test_patches_that_agree_partly_give_a_line_with_the_contrast_of_the_reference_and_a_warning():
    rng = np.random.default_rng(1)
    partly = 0
    for _ in range(50):
        seen, given = disagreeing(rng, 0.3)
        fitted = fit(seen, given)
        if not 0.6 <= fitted["agreement"] < 0.9:
            continue
        partly += 1
        assert fitted["methods"] == ["gain and offset"] * 3
        assert f"agree only partly ({fitted['agreement']:.2f}; good is 0.90" in fitted["warning"]
        if not fitted["dropped"]:
            for i, table in enumerate(fitted["tables"]):
                kept = ~cut_off(seen[:, i]) & ~cut_off(given[:, i])
                corrected = np.interp(seen[kept, i], LEVELS, table)
                assert corrected.std() == pytest.approx(given[kept, i].std(), rel=0.1)
    assert partly > 25


def test_patches_that_do_not_agree_change_nothing_and_give_a_warning():
    rng = np.random.default_rng(1)
    fitted = fit(rng.uniform(20, 230, (40, 3)), rng.uniform(20, 230, (40, 3)))
    assert fitted["agreement"] < 0.6
    assert fitted["methods"] == ["unchanged"] * 3
    assert fitted["tables"] == [LEVELS.tolist()] * 3
    assert f"do not agree ({fitted['agreement']:.2f}; good is 0.90" in fitted["warning"]


def agreeing(count, agreement):
    """Patches with exactly this agreement in every channel."""
    x = np.linspace(-1, 1, count)
    noise = np.random.default_rng(1).normal(size=count)
    noise -= noise.mean() + x * (noise @ x) / (x @ x)
    y = agreement * x / x.std() + (1 - agreement**2) ** 0.5 * noise / noise.std()
    return greys(120 + 60 * x), greys(120 + 30 * y)


@pytest.mark.parametrize(
    ("count", "agreement", "method", "more"),
    [
        (19, 0.65, "unchanged", True),
        (20, 0.65, "gain and offset", False),
        (19, 0.75, "gain and offset", False),
        (19, 0.55, "unchanged", False),
        (20, 0.55, "unchanged", False),
    ],
)
def test_fewer_than_20_patches_have_to_agree_better(count, agreement, method, more):
    fitted = fit(*agreeing(count, agreement))
    assert (fitted["patches"], fitted["methods"]) == (count, [method] * 3)
    assert ("0.60 is enough from 20, without dropped or cut-off ones." in fitted["warning"]) == more


def test_only_patches_that_are_not_cut_off_in_the_judged_channel_count():
    camera, reference = agreeing(20, 0.65)
    camera, reference = np.vstack([camera, [100] * 3]), np.vstack([reference, [100] * 3])
    camera[:3, 2] = 255
    camera[:, :2], reference[:, :2] = (
        greys(np.linspace(20, 200, 21))[:, :2],
        greys(np.linspace(20, 200, 21))[:, :2],
    )
    fitted = fit(camera, reference)
    assert fitted["patches"] == 21
    assert 0.6 <= fitted["agreement"] < 0.7
    assert fitted["methods"] == ["unchanged"] * 3


def test_one_channel_that_does_not_agree_is_enough_to_change_nothing():
    camera = greys(np.linspace(20, 220, 12))
    reference = camera + 10
    reference[:, 1] = np.roll(reference[:, 1], 6)
    fitted = fit(camera, reference)
    assert fitted["dropped"] == []
    assert fitted["methods"] == ["unchanged"] * 3


def test_wrong_pairs_do_not_count_in_the_agreement():
    camera = greys(np.linspace(20, 220, 20))
    reference = camera + 10
    reference[[1, 18]] = reference[[18, 1]]
    fitted = fit(camera, reference)
    assert fitted["dropped"] == [1, 18]
    assert fitted["agreement"] >= 0.99
    assert fitted["warning"] is None


def test_with_fewer_than_five_patches_nothing_is_judged():
    camera = greys([20, 60, 140, 200])
    fitted = fit(camera, 220 - camera)
    assert (fitted["agreement"], fitted["warning"]) == (None, None)
    assert fitted["tables"][0][100] - fitted["tables"][0][90] == 10  # an offset


@pytest.mark.parametrize("constant", ["both", "camera", "reference"])
def test_a_channel_that_does_not_vary_gets_an_offset_and_the_others_are_judged(constant):
    camera = greys(np.linspace(20, 220, 12))
    reference = 0.8 * camera + 20
    around = np.linspace(-0.4, 0.4, 12)  # less than a level apart
    camera[:, 0] = 100 + (around if constant != "reference" else np.linspace(-20, 20, 12))
    reference[:, 0] = 120 + (around if constant != "camera" else np.linspace(-20, 20, 12))
    fitted = fit(camera, reference)
    assert fitted["methods"][0] == "gain and offset"
    assert fitted["agreement"] >= 0.99
    assert fitted["warning"] is None
    assert fitted["tables"][0] == np.minimum(LEVELS + 20, 255).tolist()
    assert fitted["tables"][1] == np.round(0.8 * LEVELS + 20).tolist()


@pytest.mark.parametrize("count", [1, 2, 4, 5, 12])
def test_a_table_never_goes_down_even_for_pairs_that_make_no_sense(count):
    rng = np.random.default_rng(count)
    for _ in range(50):
        fitted = fit(rng.uniform(2, 253, (count, 3)), rng.uniform(2, 253, (count, 3)))
        assert np.diff(fitted["tables"]).min() >= 0


def test_without_patches_it_asks_for_one():
    with pytest.raises(ValueError, match="No patch shows how blue changes"):
        fit([], [])


def test_a_channel_cut_off_in_every_patch_is_named():
    with pytest.raises(ValueError, match="No patch shows how red changes"):
        fit([[100, 100, 255], [50, 50, 255]], [[90, 90, 200], [40, 40, 200]])


def test_one_patch_gives_an_offset():
    fitted = fit([[100, 110, 120]], [[110, 110, 100]])
    assert [table[100] for table in fitted["tables"]] == [110, 100, 80]
    assert [table[150] for table in fitted["tables"]] == [160, 150, 130]
    assert fitted["left_out_error"] is None


def test_four_patches_give_gain_and_offset():
    camera = greys([20, 60, 140, 200])
    fitted = fit(camera, 0.5 * camera + 40)
    assert fitted["methods"] == ["gain and offset"] * 3
    assert fitted["tables"][0] == np.round(0.5 * LEVELS + 40).tolist()
    assert fitted["left_out_error"] == 0


@pytest.mark.parametrize("count", [3, 8])
def test_samples_that_are_all_alike_give_an_offset(count):
    fitted = fit(np.full((count, 3), 100), np.full((count, 3), 120))
    assert fitted["tables"] == [np.minimum(LEVELS + 20, 255).tolist()] * 3
    assert (fitted["agreement"], fitted["warning"]) == (None, None)


def test_the_saved_file_works_with_opencv_alone(tmp_path):
    rng = np.random.default_rng(1)
    _, seen, _, given = patches(rng, wrong=0)
    fitted = fit(seen, given)
    path = save(tmp_path, "door", "till", fitted)
    assert path == tmp_path / "door_colour.json"
    assert load(path) == {"camera": "door", "reference": "till", **fitted}

    picture = rng.integers(0, 256, (40, 60, 3), np.uint8)
    tables = np.array(json.loads(path.read_text())["tables"], np.uint8)
    lookup = tables.T.reshape(256, 1, 3)
    changed = apply(picture, load(path))
    assert np.array_equal(cv2.LUT(picture, lookup), changed)
    assert np.array_equal(tables[2][picture[:, :, 2]], changed[:, :, 2])
