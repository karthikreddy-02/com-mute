# Why Com-Mute can reduce the wrong speaker

[Inspect the individual scores](../docs/results/identity.json) · [Review the original conversion tests](PIPELINE.md)

**The selected voice can match correctly, yet the estimate can contain the wrong speech.**
VoxLock extracts audio from the mix. A second model, ReDimNet, compares that audio with the selected voice sample.
The helper uses the comparison to adjust how much audio it removes.
If the estimate contains two voices, reducing subtraction brings both voices back.

## What we found

We supplied separate, clean tracks from 100 overlap clips. The verifier ranked the selected voice first every time.
We then compared the full three-second VoxLock estimate with each speaker's voice sample.
The verifier favored another speaker in 12 clips with the default filter and 13 with the wider filter.
This whole-clip comparison helps diagnose failures. The live helper checks shorter intervals.

Each column counts clips out of the same 100. An overlap pass requires every speaker to meet their limit.

| Speaker check | Default passes | Wider passes | Default harmed another voice | Wider harmed another voice |
|---|---:|---:|---:|---:|
| Current | 47 | 52 | 20 | 28 |
| Higher threshold | 33 | 39 | 12 | 16 |
| Compare known voices | 46 | 51 | 17 | 25 |

We count harm when at least one other speaker loses more than 3 dB.
Comparing voices protected three more clips per filter. It rescued no failed overlap mutes.
It lost F28 in both modes. With the default filter, selected voice reduction fell from 16.64 to 9.48 dB.
The same failure occurred when we supplied only unrelated speakers as alternatives.

The results stayed the same for the 12 stadium mixes. The default filter passed five and the wider filter passed three.
On the 24 extra overlap mixes, the pass counts stayed at nine and eleven.
Without the selected voice, comparing voices improved preservation from 23/24 to 24/24 with the default filter.
The wider filter improved from 20/24 to 22/24.

**Keep the current check.** The [four-voice experiment](FOUR_VOICES.md) tests separate estimates for the other speakers.

## Three examples

Each row shows the loss of the other voice. Lower values preserve more of that voice.

| Clip | Current check | Compare known voices | What happened |
|---|---:|---:|---|
| N08, wider filter | 12.60 dB | 5.58 dB | Another voice scored higher during part of the clip. |
| S13, wider filter | 12.25 dB | 12.25 dB | The estimate included both voices. The new check changed none of 38 decisions. |
| D12, default filter | 3.89 dB | 1.17 dB | The selected speaker was absent. The new check protected the remaining voice. |

In N08, the estimate already reduced the wrong voice by 14.02 dB before the volume and speaker checks.
The speaker check gave full strength to 15 intervals where another voice led by at least 0.10.
The new check reduced this damage. It also reduced the selected voice by only 4.82 dB, below our 15 dB goal.

## How the checks work

The [one-second helper](../native/host.py) checks the voice every 80 ms using up to 1.12 seconds of audio.
The current check uses only the selected voice. A similarity score of 0.15 already permits full subtraction.
A separate volume check can still reduce it. The browser then subtracts 94% of the adjusted estimate.
A score measures similarity. It does not give a probability.

We tested two alternatives without changing the model weights.

- **Higher threshold** requires 0.35 for full strength. We kept the original minimum strength of 20%.
- **Compare known voices** keeps the current rule unless another voice scores at least 0.35 and leads by 0.10.
  In that case, we cap the strength at 20%. The check cannot replace or separate the estimated voice.

Both thresholds are experimental. We chose them before evaluating the additional six readers.

## Test design

We reproduced all 184 scores from the [92-clip comparison](PIPELINE.md) across both filters.
The experiment used separate reference recordings and the correct selected voice for each clip.
This isolates the helper. It cannot measure mistakes when the Brave popup assigns a number during a live broadcast.

We used other passages for the competing voices and included unrelated readers in the comparison.
The missing-profile control used only unrelated readers as competitors.
The tests used clean samples for competing voices. Actual browser samples may contain speech from multiple people.

We added 24 overlap clips and eight absence tests with six different LibriSpeech readers and separate WHAM! noise.
These readers came from the earlier training archive. This experiment used the original pretrained model.
We cannot rule out exposure during pretraining. Repeated voices limit how far these findings apply.

The test requires at least 15 dB reduction of the selected voice.
Every other speaker must lose at most 3 dB. Only the second rule applies when the selected voice is absent.
For two speakers, we evaluate intervals with simultaneous speech. The stadium and absence tests use entire clips.
We measure waveform levels. We did not count audible words.

## Reproduce locally

Use the [conversion test setup](PIPELINE.md#reproduce). Run the following commands from the repository root.

```sh
python demo/check_identity.py
python demo/identity_trace.py
python demo/identity_trace.py --new-readers
python demo/identity_report.py
python demo/identity_listen.py
```

Use `--resume` on either trace command to continue an interrupted run with the same code and inputs.
Open `demo/output/identity/listen.html` locally. The player contains four examples from the public test sets.
The repository excludes the generated audio and local traces.

In the JSON, F and N identify the original and additional two-speaker mixes. S identifies stadium clips.
D identifies clips without the selected speaker. V and A identify overlap and absence tests with the six additional readers.
The `legacy` key means the default filter. The `wide` key means the optional wider filter.
The `raw` measurement subtracts 94% of the estimate before either check. The `level_only` measurement adds the volume check.
The `current`, `stricter`, `known` and `missing` measurements use the same estimate and volume check.
