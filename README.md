# Camera color match

Two fixed cameras show the same jacket in different colours. This tool gives every camera the colours of one reference
camera. You confirm which pictures show the same thing and mark the same surface in both. The result is one small file
per camera, for pictures and live video.

On a flat colour chart, with the same lamp and exposure, 40 patches cut the difference between two cameras from 16.2 to
7.7 levels of 255. [The test](#how-accurate-it-is) used compact photo cameras, not fixed ones, and no clothes.

It is for anyone who compares pictures from several fixed cameras.

![The page with the tree of cameras, one pair with its patches, and the corrected picture](docs/screen.png)

## Try the demo

You need [uv](https://docs.astral.sh/uv/).

    git clone https://github.com/pyultrasync/camera-color-match
    cd camera-color-match
    uv run colour demo

A page opens with drawn people at an entrance, a hall and a till. The hall is already matched to the entrance.
Press **till** and finish it:

1. Pair 4 is yellow: it does not fit the other pairs. Press **4**, then **Different**.
2. Four pairs have no answer yet. Press **Same**, **Different** or **Unsure**. On a same pair, drag a rectangle over the
   jacket in both pictures. With your own pictures, aim for 40 patches, from dark to bright.
3. Watch the picture, the curves and the error change after every patch.
4. Press **Save**. The till now has the colours of the entrance.

Your work stays in `colour-demo`.

## Use your own pictures

Put the pictures of each camera in its own folder: `shop/entrance/`, `shop/hall/` and `shop/till/`. Then run

    uv run colour open shop

Pick pairs on the page, or let your own embeddings propose them. This writes the 60 most alike pairs to
`shop/pairs.csv`:

    from pathlib import Path
    import numpy as np

    cameras = "entrance", "hall"  # parent first; for the next camera "hall", "till", added to the same file
    names, vectors = [], []
    for camera in cameras:
        files = sorted(Path("shop", camera).iterdir())
        names.append([f"{camera}/{f.name}" for f in files if f.suffix.lower() in (".jpg", ".jpeg", ".png")])
        rows = np.load(f"{camera}.npy")  # one row per picture, in the order of the names
        vectors.append(rows / np.linalg.norm(rows, axis=1, keepdims=True))
    alike = vectors[1] @ vectors[0].T
    best = np.argsort(-alike.max(axis=1))[:60]
    lines = [f"{names[0][alike[i].argmax()]},{names[1][i]}\n" for i in best]
    with open("shop/pairs.csv", "a") as file:
        file.writelines(lines)

You still confirm every pair. Answers go to `shop/entrance_hall_pairs.csv`. Nothing leaves your computer.

## Use the result

Saving writes `shop/till_colour.json`. It needs only OpenCV:

    import json, cv2, numpy as np

    tables = np.array(json.load(open("till_colour.json"))["tables"], np.uint8)
    lookup = tables.T.reshape(256, 1, 3)
    matched = cv2.LUT(frame, lookup)

## The cameras are a tree

Choose one camera as the reference, usually the entrance. Every other camera is matched to a parent: the reference, or a
camera that is already matched. For example:

    entrance (reference)
    └── hall
        └── till

A camera is matched to the corrected colours of its parent, so its file leads to the reference. Below a camera that
[keeps its own colours](#when-the-patches-agree-poorly) it leads only to that camera. A matched camera stays as it is
until you press **Match again**. Matched cameras below it then change too.

The same works without the page:

    uv run colour fit shop         # fits new cameras, keeps matched ones and says if their patches changed
    uv run colour fit shop hall    # matches the hall again, and every matched camera below it

## How accurate it is

A flat chart of 140 colours was photographed by 11 compact photo cameras. The table shows how far apart two cameras
show the same colour, in levels of 255. 40 patches are matched, 100 measured.

| The camera, compared with the reference | Before | After |
|---|---|---|
| Same lamp, same exposure | 16.2 | 7.7 |
| Daylight lamp, one stop darker | 37.9 | 8.8 |
| Same lamp, one stop brighter | 42.1 | 12.2 |

With the same lamp and exposure, two and three steps give about 8.3 and 8.7. The brighter camera has
cut some colours to white; no table brings them back, and the page's error leaves them out.

## When the patches agree poorly

The page and `colour fit` show how well the patches agree; 1 is perfect. From 0.90 a match may follow a curve. Below
that it only evens out brightness and contrast. Under 0.60, or 0.70 with fewer than 20 patches (dropped
and cut-off ones not counted), the camera keeps its own colours. Both give a warning.

## Where it can improve

Can you help? [Open an issue](https://github.com/pyultrasync/camera-color-match/issues).

- **Fixed cameras and clothes.** Colour accuracy is not measured there. Pictures of one colour chart would help.
- **Recognising people.** It did not help [the model we tested](docs/recognition.md), with patches placed by a rule.
  Patches chosen by a person are untested.
- **Mixed colours.** Each channel is corrected alone, so colours mixed between channels stay partly different.
- **Changing light.** When the light or a camera setting changes, match again.

## Development

The page tests need Google Chrome.

    uv run ruff check .
    uv run pytest

## Licence

Apache-2.0. The chart colours in the tests are credited in [tests/SOURCES.txt](tests/SOURCES.txt).
