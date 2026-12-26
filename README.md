# CutGuard: Cut-Aware Video Saliency

SIC Hackathon 2026, Team Saccade

After a video cut, a saliency model that reads past frames is still influenced by the previous shot. CutGuard learns how much of that old context to keep, frame by frame and location by location.

## Method

1. **Cut detection:** TransNetV2.
2. **Dual window:** frozen ViNet-S (DHF1K checkpoint, 32 frames at 224×384) runs twice after a cut.
   - `P_old`: normal window, including previous-shot frames
   - `P_new`: previous-shot frames replaced by the first new frame
3. **Spatial controller:** a three-layer CNN (about 8,400 parameters) predicts a blend weight β at each location: `P = (1 − β) P_old + β P_new`.
   - Inputs: `P_old`, `P_new` and time since the cut
   - Loss: KL divergence + (1 − CC) against human gaze
   - Blending is done on maps downsized to 56×96

## Data

- DIEM: 82 videos, 232,943 frames, 30 fps
- Gaze: fixation samples, both eyes, Gaussian blur of 3% of frame width
- Split by video: 52 training, 30 test, with related clips kept together
- 1,831 detected transitions (1,630 hard, 201 gradual; type estimated from width)
- Visual check of a random sample of 60, from still frames with AI assistance: hard 39/40 correct, gradual 17/20 correct
- Training: 369 hard cuts
- Testing: 196 hard and 36 gradual cuts
- Cuts too close to another transition, dark fade-outs, and cuts without usable gaze or a distinct old region were excluded

## Metrics

All are measured over the 30 frames after a cut.

- **Old-shot region:** the top 10% of gaze in the 10 frames before the cut, minus where viewers settle afterwards
- **Excess Bleed:** model attention on that region above human attention
- **Under-bleed:** model attention on that region below human attention
- **Total gap:** absolute difference between model and human attention there
- **CC:** correlation between predicted and gaze maps

## Test results

The reset uses `P_new` only. The fixed fade is β = (frame − 1) / 20, limited to 0–1.

### Hard cuts (196)

| Method | CC ↑ | Excess Bleed ↓ | Under-bleed ↓ | Total gap ↓ |
|---|---|---|---|---|
| ViNet-S | 0.6955 | 0.0606 | 0.0252 | 0.0858 |
| Reset | 0.6434 | 0.0387 | 0.0560 | 0.0947 |
| Fixed fade | 0.7044 | 0.0489 | 0.0276 | 0.0766 |
| MLP controller | 0.7071 | 0.0491 | 0.0281 | 0.0771 |
| **CutGuard (spatial)** | **0.7100** | 0.0483 | 0.0298 | 0.0781 |

Compared with ViNet-S, CutGuard raises CC by 0.0145, reduces Excess Bleed by 20% and reduces the total gap by 9%. Under-bleed rises by 18%.

Compared with the fixed fade, CC is 0.0056 higher (95% interval 0.0017 to 0.0086), but the total gap is 0.0015 larger (0.0004 to 0.0033).

### Gradual cuts (36)

| Method | CC ↑ | Excess Bleed ↓ | Under-bleed ↓ | Total gap ↓ |
|---|---|---|---|---|
| ViNet-S | 0.7380 | 0.0479 | 0.0083 | 0.0563 |
| Reset | 0.7393 | 0.0358 | 0.0139 | 0.0497 |
| Fixed fade | 0.7438 | 0.0445 | 0.0088 | 0.0533 |
| MLP controller | 0.7437 | 0.0453 | 0.0086 | 0.0539 |
| **CutGuard (spatial)** | **0.7464** | 0.0434 | 0.0092 | 0.0527 |

The controllers were trained on hard cuts only.

The spatial controller was the second controller evaluated on the test videos. Intervals come from resampling video groups.

## What did not help

In 5-fold cross-validation on training cuts, adding frame images and cut signals to the spatial controller did not improve results (CC 0.7252 against 0.7259 with maps only, both as three-network ensembles).

## Demo

9:16 auto-reframing, ViNet-S against CutGuard. These videos use the earlier MLP controller.

## Limitations

- The gain over a simple fixed fade is small.
- Cuts were detected automatically and only a sample was checked.
- Results cover one dataset and the first second after a cut.
- ViNet-S outputs are scored without the authors' blur step, so CC values are not comparable with the paper.

## More results (196 hard cuts)
| Method | NSS | SIM | AUC-J | Recovery (frames) | Gaze in 9:16 crop |
|---|---|---|---|---|---|
| ViNet-S | 2.989 | 0.565 | 0.932 | 2.05 | 86.81% |
| Reset | 2.770 | 0.532 | 0.919 | 5.77 | 86.49% |
| Fixed fade | 3.034 | 0.570 | 0.933 | 1.92 | 87.43% |
| CutGuard | 3.050 | 0.579 | 0.934 | 1.71 | 87.91% |

Recovery: first frame reaching 90% of ViNet-S's mean CC over frames 20-29.
Reset has lower Excess Bleed than CutGuard, but much lower CC.

## Tried and not used
- Motion memory (Farneback flow) and guided filter: no improvement.
- ViNet-S flicker ratio within shots is 0.655 (ideal 1); not improved.

## Size and speed (ViNet-S only)
- 36.3 MiB FP32; 9.9 MiB INT8 (CC 0.6400 vs 0.6423 on 100 frames).
- CPU: 1.19 s/frame FP32, 2.01 s/frame INT8. Tesla T4: 107 ms/frame.
- Not real time.

## Not yet done
Object-boundary metric (SAM 2), s-AUC, TCC, DHF1K/LEDOV experiments,
power and phone tests.

## Running

Developed in a Kaggle notebook with a GPU. Attach the DIEM dataset and run the notebook cells for data preparation, cut detection, map generation, training and testing.

## Licences and credits

- DIEM dataset: CC BY-NC-SA 3.0
- ViNet-S: CC BY-NC-SA 4.0
- TransNetV2: MIT

For non-commercial research use. Dataset files and ViNet-S weights are not included.
