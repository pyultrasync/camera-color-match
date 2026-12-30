# Does it help to recognise a person in another camera?

Not in this test. With patches placed by a rule, the patches agree so poorly that the tool leaves most of these cameras
uncorrected, so it does no harm. Correcting them all the same made one recognition model clearly worse.

## With the agreement check

The tool makes no match when the agreement of the patches is under 0.60, or under 0.70 with fewer than 20 patches. This
is the score of the model described below, in the first of five random draws:

| Pictures | Left uncorrected | Score as they are | Score with the tool |
|---|---|---|---|
| Real cameras, 40 patches | 29 of 30 | 32.3% | 32.3% |
| Real cameras, 10 patches | 28 of 30 | 32.3% | 32.2% |
| Rendered scenes, 40 patches | 24 of 36 | 89.8% | 89.8% |

Each camera counts twice, once for each half of the people.

## When every camera is corrected

These numbers belong to the tool as tested on 30 December 2026, without the agreement check.

The pictures come from 16 cameras of one site. For 117 people, the model looked for the same person, in the same outfit,
in the other cameras. The score is mean average precision: higher means the right person comes earlier in the list.

| Pictures | Score | Change in points, with its 95% range |
|---|---|---|
| As they are | 32.0% | |
| Corrected with this tool, 40 patches | 16.6% | -15.4 (-17.2 to -13.7) |
| Corrected with this tool, 10 patches | 17.1% | -14.9 (-17.0 to -13.1) |
| Average and spread of each channel set to the reference camera, no patches | 32.1% | +0.1 (0.0 to +0.2) |

With 40 patches the score fell for 111 of the 117 people. In rendered scenes with 85 people it fell too, from 89.3% to
83.3% with 40 patches. A second model, DINOv2, scored only 4.8% on the real pictures without correction, and 2.7% with
it.

## What is known about the cause

- **The patches agreed poorly.** Nobody chose them: a rule took one rectangle on the chest and one on the legs. The
  colours of the same person had a typical correlation of only 0.2 between two of the real cameras. Two sightings in the
  same camera agreed hardly better, so much of the disagreement does not come from the cameras. Light, viewing side and
  background are likely reasons, but were not measured.
- **The isotonic curve does most of the harm.** In one of the five draws, the curve in every channel cost 21 points and
  a straight line in every channel cost 4. The likely reason is that the curve turns many levels into one.
- **Brightness and contrast alone hardly matter to this model.** It gives almost the same answer when a whole picture
  gets darker or flatter, so correcting them cannot help it much. The straight line's loss comes almost entirely from
  rounding and from cutting at 0 and 255.

## What was not tested

A person who chooses clean surfaces and refuses doubtful pairs, other models made for recognising people, and other
sites.

## How it was done

Every camera was matched straight to one reference camera. The patches came from one half of the people and the score
from the other half, then the halves were swapped. This was repeated with five random draws. The scores of the
cameras that were all corrected were recalculated with separate code.

The model is `person-reidentification-retail-0288` from Open Model Zoo. The real pictures are from
[MEVID](https://github.com/Kitware/MEVID), derived from [MEVA](https://mevadata.org), [CC BY
4.0](https://creativecommons.org/licenses/by/4.0/); the people in them are actors. The rendered scenes are from
[PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) by NVIDIA, CC BY 4.0. No picture
of either is in this repository.
