# How Com-Mute removes a voice

[Listen to the Brave recordings](../docs/pipeline.html) · [Check each test clip](../docs/results/pipeline.json)

Select **First overlap**. Voice 3 starts at 1.7 seconds. Listen for Voice 2 as you switch filters.

**Wider filter** starts off each session. Enable it in the Brave popup if the selected voice stays too loud.
Turn it off if another voice gets quieter. Changing this setting restarts the helper and keeps the selected voice.
Leave **Strict mute** off to hear overlapping voices.

## What changed

[VoxLock](https://github.com/arbazsiddiqui/voxlock/blob/ece71a250e31c13b9a02700d51f65c0b8a8eae1e/voxlock/core.py#L94-L138) estimates the voice that matches a three-second sample.
Com-Mute uses that estimate to remove the voice. The browser keeps the original stereo audio.

1. The browser averages both channels. It sends 1,920 samples every 40 ms at 48 kHz.
2. The helper removes high frequencies before it takes every third sample. VoxLock receives 640 samples at 16 kHz.
3. VoxLock estimates the selected voice. Com-Mute reduces weak estimates and poor voice matches.
4. The helper converts that estimate back to 48 kHz. It tells the browser which samples match.
5. During overlap, the browser subtracts 94% of the estimate from each channel.

If the estimate includes another voice, subtraction also makes that voice quieter.
If the estimate misses part of a word, you can still hear it.
Strict mute uses a separate rule that silences both channels.

The previous filter reduced a 7.6 kHz test tone by 8.48 dB before VoxLock heard it.
The wider filter reduced it by less than 0.01 dB. It also rejected an 8.1 kHz tone by over 90 dB.
This prevents high frequencies from appearing at lower frequencies during conversion.

The new filter uses 769 coefficients and a Kaiser window. Each conversion delays the signal by 8 ms.
VoxLock adds 24 ms. The total increases from 25.25 ms to 40 ms, exactly one browser block.
The playback settings stay the same. This leaves 14.75 ms less time for computation and messaging.

## Tests with the same voice sample

We kept the original VoxLock weights, voice checks and one-second setting.
We verified both model files against [VoxLock's pinned v2 files](https://huggingface.co/arbazsiddiqui/voxlock/tree/2413b292bc2c337bfc19a9802aaf3e011e68e9c4/onnx/v2).
The [real-time VoxLock code](https://github.com/arbazsiddiqui/voxlock/blob/ece71a250e31c13b9a02700d51f65c0b8a8eae1e/voxlock/realtime.py#L48-L62) uses SoXR at LQ quality.
We tested that setting offline with Com-Mute's separator and checks. This comparison excludes VoxLock's streaming queues and start padding.

Each pass requires at least 15 dB reduction of the selected voice.
Every other voice must lose at most 3 dB. With the selected speaker absent, only the second rule applies.

| Test | Previous filter | Wider filter | SoXR LQ |
|---|---:|---:|---:|
| Original two-speaker clips | 16/32 | 19/32 | 14/32 |
| New mixes with the same readers | 17/32 | 19/32 | 14/32 |
| Selected speaker absent | 15/16 | 15/16 | 15/16 |
| Two to four speakers with stadium noise | 5/12 | 3/12 | 5/12 |

**Use the previous filter for sports by default.** The wider filter passed five more of the 64 two-speaker clips.
It also reduced the other voice by over 3 dB in 13 clips. The previous filter did that in eight.
The wider filter lost two stadium passes, S02 and S15. It gained none.

- F01, F06, F07 and F20 now passed. F00 failed because the other speaker lost 3.19 dB.
- N03, N04 and N14 now passed. In N08, the wider filter reduced the selected voice by only 5.50 dB.
  It reduced the other voice by 12.60 dB. The previous filter reduced that voice by 2.14 dB.
- All three methods failed D12 without the selected voice. The wider filter reduced the remaining voice by 5.11 dB.

A change to audio conversion can change which voice VoxLock extracts. It cannot guarantee correct speaker selection.

## What the tests measure

We generated each 48 kHz input once with SoXR HQ from the same 16 kHz source tracks.
We used the original 16 kHz voice sample for all three methods.
The offline test processes 40 ms blocks with a fixed identity check schedule.
It measures the aligned subtraction before the browser's final volume controls.
It includes the helper's silence resets while emptying its audio queue.
The earlier [transfer experiment](TRANSFER.md) used different conversion and silence handling for its helper scores.

F contains the original LibriSpeech and WHAM! mixes. N uses new combinations from the same recordings.
We scored 20 ms intervals where both voices exceeded 1% of their own average power.
D and S use entire clips. The stadium mixes use separate speech and crowd recordings.
We estimated each voice's level by fitting the original tracks to the output together.
The error measure compares the output with the mix without the selected voice. Lower error is better.
These measures cannot tell us how many words remain audible.

## Brave playback

The [listening test](../docs/pipeline.html) contains two separate Brave runs on the same 13-second public mix.
Brave learned each voice again. This can change the result. Both runs used the one-second delay.

| Reduction | Previous filter | Wider filter |
|---|---:|---:|
| Voice 3, selected | 23.00 dB | 27.00 dB |
| Voice 2 | 6.02 dB | 3.46 dB |
| Voice 1 | 0.14 dB | 0.17 dB |
| Voice 4 | 0.53 dB | 0.61 dB |
| Crowd | 3.66 dB | 3.49 dB |

Both recordings exceed the 3 dB limit for Voice 2.
An earlier attempt with the wider filter switched to regular playback during the mix.
The next run kept the delay and reported zero late blocks. We could not establish the cause of the switch.
We repeated the test after adding the popup control. The helper returned 488 blocks with no late blocks.
Voice 3 lost 25.15 dB and Voice 2 lost 4.29 dB. Switching the filter off and on kept Voice 3 selected.
We did not test a live broadcast.

## Reproduce

Use the [Brave test setup](../README.md#reproduce-the-tests) and the [public audio sources](../README.md#audio-credits).
Install the native requirements, SoundFile 0.13.1 and soxr 0.5.0.post1 in the test environment.
The installed helper needs no additional packages.

```sh
python demo/prepare.py
python demo/prepare_ovc.py
python demo/compare_pipeline.py
```

The script writes demo/output/pipeline.json. To build the listening test, first run the following commands.

```sh
python demo/compare.py demo/output/sources
mkdir -p demo/output/pipeline
node tests/brave.cjs --filter --one-second
python demo/score_brave.py --one-second
cp demo/output/one_second.wav demo/output/pipeline/legacy.wav
cp demo/output/one_second.json demo/output/pipeline/legacy.json
node tests/brave.cjs --filter --one-second --wide
python demo/score_brave.py --one-second
cp demo/output/one_second.wav demo/output/pipeline/wide.wav
cp demo/output/one_second.json demo/output/pipeline/wide.json
python demo/build_demo.py --pipeline
```
