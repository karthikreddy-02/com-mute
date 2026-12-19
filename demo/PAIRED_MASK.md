# Does training on two selections improve selective muting?

[Listen to the comparison](../docs/paired.html) or inspect the [case scores](../docs/results/paired.json).

## Results on 12 overlap clips

The combined changes reduced the target more, but also removed more of the other voices.
We kept the installed helper unchanged.

| Method | Median target reduction | Median loss across other voices | Mute passes | Selection passes |
|---|---:|---:|---:|---:|
| Guided control | 9.79 dB | 1.96 dB | 3 | 6 |
| More data only | 8.78 dB | 1.25 dB | 2 | 6 |
| New objective only | 13.93 dB | 4.52 dB | 1 | 7 |
| Both changes | 11.17 dB | 2.64 dB | 2 | 6 |
| Both changes without VoxLock | 5.19 dB | 7.49 dB | 0 | 0 |
| Regular helper | 11.48 dB | 2.47 dB | 4 | 4 |

A mute pass requires at least 15 dB of target reduction and at most 3 dB loss for each other voice.
The [earlier one-second helper test](../docs/results/delays.json) passed 5 of the same 12 clips.
The selection test below uses a different measure.
On three clips without the target, the combined model had a median relative error of −4.16 dB.
The regular helper had less error at −8.76 dB. The small sample and single training seed limit these conclusions.

## Experiment

We kept the [network architecture](NEURAL_MASK.md) unchanged.
Each guided model starts from the same weights and receives 72 updates with eight examples per update.
The control uses its own fixed seed. The earlier experiment initialized Guided after training Direct.
Use the control here to measure the effect of each change.

- The original set contains 48 three-second mixes.
- The expanded set adds 48 new mixes. Each mix has two different voice selections.
  We switch the target and the first other voice. For solo speech, one selection asks the model to preserve everything.
- The expanded set contains 144 examples from 96 mixes. Some examples reuse speech.
  We expanded the pool from 80 to 319 speech clips from the same eight readers.
  We used the existing public archive and separate crowd intervals.
- The new objective measures residual target speech and damage to the remaining mix separately.
  It doubles the penalty for residual target speech. It triples the distortion penalty when the target is absent.
  We chose these weights before evaluation. The model receives the separate sources only for scoring during training.

The [original evaluation](NEURAL_MASK.md) uses seven different readers across 18 clips.
We reused these clips for development. They cannot establish accuracy on new broadcasts.
We also swapped the selection on each of the 12 overlap clips.
Each new selection uses another passage from the new target speaker.
One test asks whether the selected voice loses over 3 dB more than the other candidate in both directions.
This test checks whether the filter follows the selection. It does not measure complete removal.

## Reproduce

Follow the [original setup](NEURAL_MASK.md#reproduce) through the cancel_data.py step.
Run these commands from the repository root.

```sh
python demo/expand_masks.py
python demo/swap_targets.py
python demo/check_neural_mask.py
python demo/train_paired.py
python demo/build_demo.py --paired
```

The training script writes weights, a report and audio under demo/output/paired/.
The player compares the regular filter with both guided models on the same 13-second scene.
