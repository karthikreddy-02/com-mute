# Can a neural mask mute one speaker?

This offline experiment leaves the installed Brave extension and Mac helper unchanged.

## Results on 12 clips with overlapping voices

The existing one-second mode remains the better choice for muting.
[Listen to the comparison](../docs/neural.html) or inspect the [scores](../docs/results/neural.json).

| Method | Median target reduction | Median loss across other voices | Clips that passed |
|---|---:|---:|---:|
| Direct | 0.48 dB | 0.35 dB | 0/12 |
| Guided | 7.53 dB | 0.77 dB | 1/12 |
| Projection | 16.70 dB | 3.77 dB | 4/12 |
| Regular | 11.48 dB | 2.47 dB | 4/12 |
| [One second, previous run](../docs/results/delays.json) | 17.05 dB | 2.36 dB | 5/12 |

A clip passes if the target loses at least 15 dB and each other speaker loses at most 3 dB.
We estimate the gain for each source by fitting all original tracks to the output together.
The one-second comparison uses the same test mixtures from an earlier run.

Direct reduced the target by 0.45 dB with the wrong profile. This nearly matches the correct profile result.
Guided preserved more of the other voices than Regular but left more of the target.
Projection removed more target speech than Guided and damaged other voices more.
When the target was absent, Guided also had higher median reconstruction error than Regular (−5.29 versus −8.76 dB).
These results give us little evidence that Direct learned to select an unfamiliar voice.

## How the model works

We split the recording into short, overlapping windows. Each window gives us 257 frequency values.
ReDimNet describes the selected voice with 192 numbers from a separate three-second recording.
We add the same 192 numbers to each row. Each row now contains 449 numbers.

A recurrent network (GRU) tracks earlier windows. Attention lets each window use earlier windows and itself.
The model returns 257 multipliers per row. A multiplier of 0 removes a frequency component.
A multiplier of 1 keeps it. The model keeps the original phase, which limits recovery when voices overlap.

We train two models for 12 passes over 48 three-second mixtures.
Each model minimizes the average absolute difference between complex spectra.
The desired audio contains the other voices and crowd.

- **Direct** uses only the mixed audio and voice profile.
- **Guided** also uses VoxLock's estimate of the selected voice.
  We project the estimated remaining sound onto the mixture phase and limit the multiplier to [0, 1].
  The network adjusts this multiplier in logit space.
- **Projection** applies that same projection without the network.
- **Regular** runs the existing helper without extra playback delay.
- **Direct with wrong voice** gives Direct a profile absent from the recording.
  We still measure the original target for comparison.

## Reproduce

Use a separate Python 3.11 environment with the [native dependencies](../native/requirements.txt) and PyTorch 2.7.0.
Install the existing local models and ffmpeg as described in the [project instructions](../README.md).

```sh
python demo/prepare.py
python demo/compare.py demo/output/sources
python demo/cancel_data.py
python demo/check_neural_mask.py
python demo/neural_mask.py
python demo/build_demo.py --neural
```

The training script writes model weights, scores and six WAV files to demo/output/neural/.
Compare original.wav, regular.wav, direct.wav and guided.wav with ideal.wav on the same 13-second scene.
The last command builds the [offline listening test](../docs/neural.html).
The ideal mix uses the original separate tracks. The models never receive those tracks during inference.

We use the [existing public recordings, split and credits](CANCELLATION.md).
The evaluation uses 18 short mixtures with different readers from training.
Three omit the target. Three contain only the target and crowd.
The remaining 12 contain overlapping speech. Several clips reuse readers and recordings.
The model processes whole clips offline. Attention excludes future frames, but the analysis windows overlap.
These tests do not measure live latency, word intelligibility or performance on a real broadcast.
