# IFE reader

This project reads immunofixation electrophoresis (IFE) gels. Given a photo, it reports which monoclonal
proteins are present in each sample (IgG, IgA or IgM with κ or λ, and free κ or λ light chains), shows the bands
it relied on, and flags the samples a human should check.

![Example output](reports/example_overlay.jpg)

> **Research prototype, not a medical device.** It was trained and tested only on computer-generated images.
> Its performance on real patient gels is unknown.

This is the model behind the Second Look station. It was developed as a separate project (IFE reader); this page keeps
its documentation, with the paths changed to this repository.

**Use it:** [In the station](#in-the-station) · [See what the model sees](#see-what-the-model-sees)<br>
**Understand it:** [The task](#the-task) · [Data](#data) · [How it works](#how-it-works) · [Why this model](#why-this-model) · [Results](#results) · [Limits](#limits)<br>
**Work on it:** [Retrain and test](#retrain-and-test) · [Code map](#code-map)

## In the station

The trained models are in `models/ife/`, so there is nothing to train. `model.py` at the top of the repository connects
them to the station: it turns a photo into samples, and the scores into the station's answers, marks and evidence.
From a terminal, `python analyze.py photo.jpg` reads one photo with the same models.

| Picture | What it needs |
|---|---|
| Photo of a 9-sample gel | the whole gel with its printed marks; it can be sideways or upside down |
| Image of one sample | lane letters at the top, albumin at the bottom |
| Several single samples on one page | the same, with clear gaps between them |

## See what the model sees

The station shows this under **What the computer saw**, once the sample has been read by a person.

![Explanation of one sample](reports/example_explanation.jpg)

1. **How sure, for each antibody:** the score of each of the 8 patterns, and how far the five networks differ.
2. **Where it finds a band:** the model's own score for each pattern at each height. The final score comes from
   the strongest row, so this is the decision itself.
3. **What the answer depends on:** each small piece of the image is smoothed away in turn and the model is run again.
   The stronger the orange, the more of the score is lost without that piece. Click a pattern to see its map.

Above the panels, short sentences give the main effects in words, along with any pattern that was considered but not
reported.

**Can the maps be trusted?** `scripts/check_explanations.py` tests them on validation samples, using a network that
never saw them. For all 137 correctly detected clones checked, the map picked out the right lanes and the right
height. An untrained network, as a control, picked the right lanes about 20% of the time. Removing pieces of the gaps
between lanes never cost more than 3% of a score, so these answers don't rest on the background.

A map shows what the model used, not whether the answer is right. A wrong answer can have a tidy map. Pieces are also
removed one at a time, so evidence that is present in two places can look weaker than it is.

## The task

Each sample has six lanes: a reference lane showing all proteins (ELP or SP), then G, A, M, κ and λ.

- **Intact antibody:** a sharp band at the same height in one heavy lane (G, A or M) and one light lane (κ or λ).
- **Free light chain:** a sharp band in κ or λ with no partner in G, A or M.
- **Negative:** only diffuse smears, which are normal antibodies.

A sample can contain several of these at once. The data has 66 different answers, but all are combinations of the
same **8 patterns**, so the model answers 8 independent yes/no questions. This lets it handle rare combinations, or
ones it has never seen.

## Data

| | Gels | Strips |
|---|---|---|
| Content | 500 photos, 9 samples each (4,500) | 4,321 images, one sample each, 128×128 px |
| Origin | computer-rendered | simulated set from the [Deep Collocative Learning](https://github.com/lookwei/collocative-learning-4-IFE) paper |
| Combinations | up to 3 clones per sample | negative or a single pattern |
| Locked test | 100 photos (900 samples) | 866 images |
| Development | 400 photos in 5 folds | 3,455 images in 5 folds |

The audit led to three decisions:

- **New splits.** The supplied train/test folders and `FOLD` column are not used. Samples from one photo always stay
  together, and so do near-identical strips. About 20% of strips have a near-copy, usually in another supplied fold.
- **Gel labels are reliable.** Every labelled band was checked against the pixels. No label errors were found, and
  only 2 of 3,974 bands were too faint to measure clearly. Some strip labels are debatable.
- **Strip backgrounds give away the answer.** A simple linear model that sees only the gaps *between* lanes reaches
  83% balanced accuracy (chance is 11%). A good score on strips therefore doesn't prove that a model reads bands, so
  training and testing both account for this.

## How it works

```
photo ──> 1. locate samples ──> 2. straighten and crop ──> 3. five LaneNets ──> 4. answer, or refer
```

**1. Locate the samples.** The station first finds them by the gels alone (`ife/gels.py`, no network), at any page size
and spacing, and uses the network below as a check. **`locator.py`** (2.3 M parameters): A small network finds the 16 printed registration marks.
It first estimates the overall layout, because the marks look alike, then refines each position. A geometric fit
(RANSAC homography) ignores outliers and gives the position of every sample. The worst corner is typically off by
1.4 px on an 1800 px photo.

**2. Straighten and crop** (`geometry.py`, `strips.py`). Every sample is mapped to one standard layout, with the same
lane positions and albumin at the top. Strips are flipped and their lane letters removed.

**3. Read the bands** (`model.py`, LaneNet, 0.96 M parameters). LaneNet follows the way an expert reads a gel:

- The same small image network processes each lane, keeping the exact height of what it sees.
- The six lanes are then compared row by row, to find bands that line up.
- Each of the 8 patterns gets a score at every height. The strongest rows give the answer, and their position shows
  where the band is.

**4. Answer or refer** (`predict.py`). Five LaneNets, each trained on a different four-fifths of the development data,
are averaged. A sample is referred if confidence is below 0.5 or the sample grid could not be located reliably.

**Pictures that aren't IFE samples** (`input_check.py`). The classifier alone calls a blank or unrelated picture
"Negative" with high confidence. Before a single-sample image gets an answer, its layout is therefore compared with
known samples, and it is refused if too different. This caught 602 of 603 unrelated or blank pictures and wrongly
refused 6 of 1,414 held-out samples. It learned from synthetic images, so it may refuse some real scans. Gel photos
don't need it: they are recognised by their gels or printed marks.

### Training

The loss combines the 8 yes/no answers with the known height of each band, so the network learns *where* to look as
well as what to answer. Both sources are used equally, and rare patterns are drawn more often.

Augmentation matters most for generalisation (`augment.py`):

| Step | Purpose |
|---|---|
| Swap κ/λ or G/A/M lanes, together with their labels | balance rare types; avoid tying a type to a height |
| Add two samples together in optical density | create realistic new combinations |
| Exchange band-free lanes and gaps between images | make the background useless as a clue |
| Vary zoom, tilt, blur, resolution, noise, stain, lighting and dust | cope with other scanners and gels |

## Why this model

Published IFE work mostly applies standard image networks to the whole picture, or models the match between heavy and
light lanes explicitly ([Hu et al. 2023](https://academic.oup.com/clinchem/article/69/2/130/6953348), Deep Collocative
Learning 2021). LaneNet takes the second route because that match *is* the diagnosis. Here is how the options compared
on validation fold 0:

| Option | Gels | Strips | Verdict |
|---|---|---|---|
| Hand-written rule, no learning¹ | 99.8% | – | strong on clean gels, 42% on tilted ones |
| LaneNet, gels only | 100% | 72.9% | does not transfer |
| ResNet-18, both sources | 99.4% | 97.7% | 12× larger, no better |
| LaneNet, both sources | 100% | 97.8% | solid base |
| **LaneNet, both sources, stronger augmentation** | **100%** | **97.3%** | **chosen: best on unseen gels** |

¹ Cross-validated over all development gels.

Differences of a few tenths of a percent on one fold are noise. The final choice was based on **transfer**: training on
one source and testing on the other.

| Whole answer right on an unseen source | Before | After stronger augmentation |
|---|---|---|
| Trained on strips, tested on gels | 81.1% | **90.7%** |
| Trained on gels, tested on strips | 72.9% | **76.1%** |

Doubling the training time brought no clear gain. Raising the decision cut-off from 0.5 to 0.6 would add 0.8 points of
accuracy on strips but miss three times as many abnormal samples, so it stays at 0.5.

The referral numbers below were measured when a band needed a score of 0.75. Since 2026-12-23 the station reports a band
from 0.70 (`positive_from` in `models/ife/config.json`); ruling one out still needs 0.25 or less.

## Results

### Locked test

Scored once, after the model and thresholds were frozen. "Whole answer right" means that every pattern is correct.

| | Gels, from the raw photo | Strips |
|---|---|---|
| **Whole answer right** (95% interval) | **99.9%** (99.7–100) | **97.2%** (95.7–98.3) |
| Abnormal samples detected | 100% | 99.6% (254 of 255) |
| Negatives correctly cleared | 100% | 98.2% |
| Referred to a human | 0.2% | 14.1% |
| Accuracy on samples not referred | 100% | 99.6% |

The one missed abnormal sample had low confidence and was referred. Cross-validation gives similar figures (99.9% and
96.8%), so there is no sign of overfitting. For comparison, the first model, trained on gels only, scored 74.9% on the
same strips, where always answering "Negative" scores 70.6%.

### Does it really read the bands?

These tests use validation strips, across all five folds:

- **Band moved** into a negative image: the answer follows it 93% of the time.
- **Band erased:** the answer becomes Negative 97% of the time.

### Degraded images

Across 11 kinds of degradation (compression, blur, noise, fading, tilt and others), one final-design network averages
99.8% on validation gels, and its worst case is 99.6%. The first LaneNet fell to 72% at 3° of tilt, which is why tilt
is now part of training.

## Limits

- **No real gels.** Both sources are synthetic. Expect a clear drop in a new lab; the transfer table above (76–91%) is
  the best available guide. Test on expert-labelled scans that were kept out of training before relying on it.
- **Typical errors:** a dense normal IgG smear read as IgG-κ, or an extra free light chain next to a real clone.
- **Little evidence for rare types:** the strip test has only 7 IgM-λ and 10 free κ samples.
- **Not covered:** IgD, IgE, heavy chains without a light chain, and other gel layouts.
- **Slightly optimistic figures:** the augmentation was chosen on fold 0, which the transfer table also uses. Lane
  positions and band-height units were calibrated on all images, including the test sets.
- **The locked tests have now been used.** Further tuning needs new test data to be judged fairly.

## Retrain and test

You only need this section to change the model. Run the commands from the top folder of the repository, after
`pip install -r training/lanenet/requirements.txt`. The data folder is `data/`, or the one named by `IFE_DATA`. Developed on an M1 Pro with Python 3.13 and PyTorch 2.9; training uses
the Mac GPU (MPS), or CUDA if available.

**Prepare the data.** Put the two gel folders and their answer files in `data/raw/` (`train/`, `test/`,
`train_answers.csv`, `test_answers.csv`), then run:

```bash
python3 training/lanenet/scripts/prepare_data.py                      # splits and crops for the gels
python3 training/lanenet/scripts/prepare_strips.py IMAGE_DIR CSV      # same for the strips
python3 training/lanenet/scripts/audit_labels.py                      # optional: check gel labels against the pixels
```

**Train.** These are the settings of the final model. Allow about 6 minutes per fold on an M1 Pro.

```bash
python3 -m ife.locator --epochs 40                   # replaces models/ife/locator.pt
for f in 0 1 2 3 4; do python3 -m ife.train --name my_run --epochs 10 --vzoom 0.25 --mix 0.3 --fold $f; done
```

**Evaluate.**

```bash
python3 training/lanenet/scripts/evaluate.py oof my_run               # cross-validated results
python3 training/lanenet/scripts/stress_test.py my_run                # degraded images, fold 0
python3 training/lanenet/scripts/check_locator.py                     # accuracy of the sample locator
python3 training/lanenet/scripts/fit_input_check.py                   # refit and measure the "is this an IFE sample?" check
python3 training/lanenet/scripts/check_explanations.py --run my_run   # do the visual maps point at the real bands?
python3 training/lanenet/scripts/rule_baseline.py                     # hand-written rule, for comparison
python3 training/lanenet/scripts/evaluate.py final my_run             # freeze as the final model (replaces models/ife/member*.pt)
python3 training/lanenet/scripts/evaluate.py test                     # locked test (replaces the files in reports/)
```

After replacing the models in `models/ife/`, give them a new name in `model.py` (`SHIPPED`), so that every record says
which model answered it.

**Run the station's tests** on real sheet photos (the prepared data is needed):

```bash
IFE_DATA=/path/to/data python3 -m pytest tests
```

**PyTorch bug on Mac GPUs (seen in 2.9).** `grid_sample` silently returns wrong pixels when given a permuted tensor,
and then for later calls in the same process. Call `.contiguous()` first. The code does this and a test checks it.

## Code map

In a hurry? Start with `ife/model.py` (the network) and `ife/predict.py` (from photo to answer).

| Path | Role |
|---|---|
| `model.py` | connects the networks to the station |
| `ife/labels.py`, `geometry.py`, `strips.py`, `data.py` | answers and patterns, layouts, loading |
| `ife/locator.py`, `model.py`, `augment.py`, `train.py` | networks, augmentation, training |
| `ife/predict.py` | prediction on new images |
| `ife/explain.py` | the evidence behind an answer |
| `ife/finetune.py` | adapts the networks to a lab's own verified gels ([how](../../docs/model_updates.md)) |
| `ife/input_check.py` | refuses pictures that aren't IFE samples |
| `ife/metrics.py`, `stress.py` | scores and image degradations |
| `models/ife/` | trained models |
| `training/lanenet/scripts/` | data preparation, evaluation, rule baseline |
| `training/lanenet/reports/` | locked-test output, explanation and input checks, example images |
