# Can we protect three voices while muting one?

[See every score](../docs/results/four_voices.json) · [Review the earlier speaker checks](IDENTITY.md)

**Four parallel estimates preserved more of the other voices. They also weakened the mute.**
When all four people spoke, the current filter passed 5 of 96 mute choices. Protection passed 3.
We kept this experiment separate from the installed filter.

## What went wrong

We gave VoxLock a separate reference recording for each reader. Each copy processed the same mix.
We compared each estimate with all four original voice tracks during simultaneous speech.
Only 56 of 96 estimates matched the intended voice most closely.
In 23 of 24 clips, at least two estimates matched the same speaker most closely.

| Example | Closest voice for estimates 1, 2, 3 and 4 | Result |
|---|---|---|
| M00 | 4, 3, 3, 4 | Voice 4 dominated estimates 1 and 4. |
| V06 | 1, 1, 1, 1 | All four estimates favored Voice 1. |
| M05 | 1, 2, 3, 4 | Only the mute for Voice 1 passed with either method. |

We measured the absolute cosine similarity between audio waveforms. Even a weak match can rank first.
This test identifies shared audio. It cannot measure the accuracy of automatic speaker selection in Brave.

We also let each mute request use whichever of the four outputs passed, using the original tracks to score them.
This added **zero** passes for either method. Switching the four outputs alone cannot fix these failures.
The next experiment should test a model that separates simultaneous voices together.

## Same audio, different subtraction

We mixed 24 three-second clips. We selected each of the four readers once per clip.
These 96 choices share audio and readers. They do not represent 96 independent broadcasts.
We scored 29.90 seconds of simultaneous speech across 72 seconds of audio.

A pass requires at least 15 dB reduction of the selected voice.
Every other speaker must lose at most 3 dB. A pass can still leave words audible.

| Method | Selected voice met 15 dB | Another voice lost over 3 dB | Both goals met | Median selected reduction | Median largest other loss |
|---|---:|---:|---:|---:|---:|
| Current | 12 | 53 | 5 | 4.32 dB | 3.20 dB |
| Protect three | 9 | 37 | 3 | 3.37 dB | 2.16 dB |
| Same energy, uniform reduction | 10 | 44 | 3 | 3.83 dB | 2.76 dB |

Protection gained V07 Voice 2. It lost M00 Voice 4, M13 Voice 4 and V04 Voice 2.
In M00, protection reduced Voice 4 by 14.38 dB. The current filter reduced it by 16.58 dB.
The protected output came closer to the ideal waveform in 65 of 96 choices.
Scoring the entire clips changed the result to 6 passes with protection and 5 with the current filter.

### Earlier clips

We reproduced the earlier scores for all 18 [comparison clips](PIPELINE.md) below.

- Both methods passed the same 5 of 12 stadium clips with two to four speakers.
- Protection still failed F05, F23, N06, N08 and N20. We used the wider filter for N06 and N08.
- In D12, the selected voice never spoke. Protection reduced the other speaker's loss from 3.89 to 2.47 dB.

The separate 13-second demo contains staggered speech. Protection reduced Voice 2's loss from 3.63 to 2.43 dB.
Voice 3 was the target. Its reduction fell from 26.15 to 24.45 dB.

## Processing time

We ran the four estimates sequentially and in parallel on M00 and V07 on the same Mac.
All eight estimates matched exactly at 16 kHz. Parallel processing ran about 3.6 times as fast.

| Time for each 40 ms of audio | Mean | Median | 95th percentile | Over 40 ms |
|---|---:|---:|---:|---:|
| Sequential, two clips | 155.52 ms | 149.54 ms | 229.48 ms | 108 of 108 |
| Parallel, same clips | 43.34 ms | 40.49 ms | 64.71 ms | 54 of 108 |
| Parallel, all 24 clips | 44.43 ms | 53.19 ms | 69.74 ms | 653 of 1,296 |

The helper queues 21 blocks before returning verified audio. We excluded those blocks and the final silence from timing.
These times include four conversions in each direction, four estimates and the speaker checks.
They exclude enrollment, the protection calculation, browser communication and playback.
The mean already exceeds 40 ms. A playback buffer can absorb occasional slow blocks.
We did not measure live playback or battery use.

## Method

We used public [LibriSpeech](https://www.openslr.org/12/) recordings and the [stadium recording](../README.md#audio-credits).
M00 to M15 use eight readers from test-clean. V00 to V07 use six different readers from train-clean-360.
Each clip uses four different readers. Each three-second reference uses another passage from the same reader.
We mixed the speech at different levels with recorded crowd noise. We used no private audio or live commentary.

The [generator](four_voice_audio.py) sends the same 48 kHz audio to four independent one-second filters.
Each filter keeps separate history. They share frozen model weights.
We ran each speaker check synchronously within its worker to remove scheduling differences.
The installed helper runs those checks asynchronously.

The [comparison](four_voice.py) uses the aligned estimates at 16 kHz.

1. **Current** subtracts 94% of the selected estimate.
2. **Protect three** compares the four estimates at each frequency every 8 ms using 32 ms windows.
   It keeps the usual subtraction wherever the selected voice dominates.
   Elsewhere it multiplies subtraction by the selected magnitude divided by the strongest other magnitude.
3. **Same energy** reduces subtraction uniformly across the clip to match the energy removed by protection.
   This checks whether protection helps more than reducing the overall strength.

The clean tracks enter scoring only. We split each original voice into 20 ms intervals.
We counted simultaneous speech when each voice exceeded 1% of its own mean power.
This rule estimates activity and can include breaths. We fitted all four voice levels and the crowd together.
The ideal mix contains the three remaining voices and the crowd.
The error score compares the output waveform with that ideal. Lower values indicate less error.

## Reproduce and listen

Use the [conversion test setup](PIPELINE.md#reproduce). Prepare the public audio with the first two commands below.

```sh
python demo/prepare.py
python demo/prepare_ovc.py
python demo/check_four_voice.py
python demo/four_voice_audio.py
python demo/four_voice.py
python demo/four_voice_listen.py
```

Use `--resume` with `four_voice_audio.py` only to continue the same run with unchanged inputs and code.
The scripts keep the recordings, estimates and player in `demo/output/four_voices/`.
Open `listen.html` locally. Choose **V06**, then Voice 3. Compare **Voice alone** with **Model estimate**.
Switch between **Current mute**, **Protect three** and **Ideal mix** during playback.
The player uses the same volume adjustment for every track in each clip.
