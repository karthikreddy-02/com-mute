# Testing own-voice cancellation on overlapping speech

This pilot implements the small causal model from [Østergaard et al., Interspeech 2026](https://www.isca-archive.org/interspeech_2026/stergaard26_interspeech.pdf).
It targets row d2 of [Table 1](https://arxiv.org/html/2606.23332v1#S4.T1).
The paper calls the selected speaker the "own voice."
The model receives another passage from that speaker and a noisy conversation.
It should return the other person’s clean speech.
Com-Mute also needs to preserve the crowd. These goals differ.

[Listen to the four-reader comparison](../docs/ovc.html) · [Inspect the measurements](../docs/results/ovc.json)

## Findings

The pilot usually lowered both voices. It passed the two-way selection test on 2 of 32 mixtures.
It passed the stricter Com-Mute rule on none of them. We left the installed helper unchanged.

The paper reports 11.47 dB for two speakers. Our pilot reached 1.99 dB mean SDR, up 2.64 dB from the input.
The authors used about 1,953 times as many updates. This small run cannot confirm or refute its result.

| Method on 32 overlap clips | Mean SDR | Mean scale-invariant SDR | Median target reduction | Median other voice loss | Mute passes |
|---|---:|---:|---:|---:|---:|
| Input | −0.65 | −0.67 | 0 | 0 | 0 |
| Half volume | 2.46 | −0.67 | 6.02 | 6.02 | 0 |
| Regular, 2 s reference | 0.58 | −0.22 | 0.91 | 0.38 | 2 |
| One-second delay, 2 s reference | 0.59 | −0.12 | 0.88 | 0.37 | 1 |
| Regular, 3 s reference | 5.85 | 4.74 | 14.02 | 0.61 | 13 |
| One-second delay, 3 s reference | 6.26 | 5.21 | 15.61 | 0.65 | 16 |
| OVC pilot | 1.99 | −2.33 | 10.89 | 9.15 | 0 |

All values except counts use dB. A smaller loss for the other voice is better.
Lowering the whole mix to half amplitude beat the pilot on SDR.
It left scale-invariant SDR unchanged because it preserved the ratio of the two speakers.
The pilot's scale-invariant SDR fell, which indicates worse separation or distortion.

Both speakers were active for 67.78 seconds under the energy rule below.
Within those windows the pilot reduced the target by 10.74 dB and the other speaker by 9.43 dB.
It passed the mute rule on 0 of 32 clips using just those windows.
The one-second helper with its normal three-second reference reduced the target by 15.90 dB in those windows.
It reduced the other voice by 0.78 dB and passed 16 of 32 clips.
Padding two seconds of speech with silence gave much worse results.
This comparison changes both speech duration and padding. It cannot isolate either effect.
On 16 denoising clips, the pilot scored 3.61 dB versus 5.87 dB for the input.
On the separate stadium mixes, the pilot reduced the target by 8.09 dB and other voices by 8.96 dB.
It passed 0 of 12 stadium clips. The [earlier one-second helper run](../docs/results/delays.json) passed 5 of 12.

## Speed

We timed 1,000 consecutive one-millisecond hops on a single CPU thread after five warmups.
The native Mac implementation took 0.095 ms per hop at the median and 0.113 ms at the 95th percentile.
No measured hop exceeded one millisecond in this short run.
The maximum sample difference from PyTorch was below 0.0000001.
The Python streaming implementation took 0.704 ms per hop at the median.
The paper reports a median processing ratio of 0.82 on different hardware and a different runtime.
None of these timings include browser buffers, speaker enrollment or the initial 32-sample analysis window.

## What we reproduced

| Setting | Paper | Local pilot |
|---|---|---|
| Main network | 15 causal Mamba-MinGRU blocks, width 128 | Same depth and width |
| Speaker encoder | 5 bidirectional blocks | 5 blocks with tied forward and reverse recurrences |
| Main and speaker parameters | 2.17M and 1.63M | 2.10M and 1.59M |
| Mixture and reference | 3 seconds and 2 seconds at 16 kHz | Same |
| Speech | LibriSpeech train-clean-360 and test-clean | Disjoint subsets with 6 training and 8 test readers |
| Noise | WHAM! | 52 training and 25 test recordings |
| Updates × batch | 1,000,000 × 8 | 512 × 8 |
| Optimization | AdamW, linear decay from 0.0005 | Same schedule over fewer updates |
| Streaming | ExecuTorch C++ on an Intel i7-13700 | PyTorch and a separate C++ implementation with Apple Accelerate |

We found no public author checkpoint or exact training code. We initialized the model from scratch.
We chose a four-tap depthwise convolution, 192 auxiliary channels and mean pooling over reference frames.
The main network uses two channels per hidden unit for the recurrence and a separate output gate.
We average the forward and reverse auxiliary scans. We did not reproduce the exact Hydra implementation.
The network multiplies the intermediate features by the speaker embedding after block eight.
The decoder reconstructs the waveform from 256 learned features with a sigmoid mask.
The analysis window contains 32 samples. The stride contains 16.

We implemented equations 1–5 in [ovc_net.py](ovc_net.py).
The training loss compares waveforms and changes when the desired output is silence.
We draw speech ratios uniformly from −5 to +5 dB and training noise ratios from 0 to 25 dB.
We independently remove each speaker with probability 0.1.
When both speakers drop out, we keep background noise and ask for silence.
We use the first channel of WHAM! and scale each base speech crop to an RMS of 0.04.

## How we tested it

- **Overlap (F)** uses 32 three-second mixes with both speakers and a speech-to-noise ratio from 10 to 20 dB.
- **Simultaneous speech** scores only 20 ms windows where both clean voices exceed their own energy thresholds.
  Each threshold equals 1% of that speaker's average power in the clip. This approximates speech activity.
- **Denoising (D)** uses 16 mixes without the selected voice and a ratio from 0 to 10 dB.
- **Voice selection** repeats each F mix with another passage from the opposite speaker.
  Both choices must reduce the selected voice by over 3 dB more than the other voice.
- **Mute quality** requires at least 15 dB reduction of the selected voice and at most 3 dB loss for each other voice.
  We estimate gains by fitting the known source waveforms together. The paper does not use this pass rule.
- **Com-Mute** uses a separate set of 12 existing stadium mixtures with two to four speakers.
  The four-reader player uses a separate 13-second clip. Its ideal output retains the crowd.

We compare the same F and D inputs with the installed filter design offline.
The helper expects three seconds of reference audio. We append one second of silence to the same two-second passage.
We repeat the F comparison using the complete three-second reference. The output keys end with `_3s`.
We run the identity checks synchronously. This comparison excludes browser capture, scheduling, discovery and playback.
The paper's Table 1 refers to both SDR and improvement. We report both to avoid conflating the two.
We calculate SDR as 10 log10 of clean speech energy divided by squared waveform error.
Improvement subtracts input SDR for each clip. We also report scale-invariant SDR separately.
We did not run the paper's predicted listening-quality metric or its other architectures.
Repeated readers and noise clips limit generalization. This pilot cannot establish the paper's final accuracy.

## Reproduce the local pilot

Use Python 3.11 with PyTorch 2.7.0, SoundFile 0.13.1 and the [native requirements](../native/requirements.txt).
For the helper comparison, install the existing models per the [README](../README.md).
The listening test and stadium comparison require the original [demo fixtures](CANCELLATION.md).
Run the commands from the repository root. Training used the Mac GPU. Use cpu or cuda on other devices.

```sh
python demo/prepare_ovc.py
python demo/check_ovc.py
python demo/check_ovc_audio.py
python demo/train_ovc.py --device mps --steps 512
python demo/ovc_baseline.py
python demo/evaluate_ovc.py
python demo/ovc_baseline.py --normal-reference
python demo/evaluate_ovc.py --add-normal-controls
python demo/time_ovc.py
python demo/build_demo.py --ovc
```

The preparation script verifies 240 MiB of public archive ranges. It reuses the earlier 64 MiB test archive.
[LibriSpeech](https://www.openslr.org/12/) supplies the speech and [WHAM!](https://wham.whisper.ai/) supplies the noise.
The repository includes scores and a player using the [existing credited audio](../README.md#audio-credits).
It excludes model weights, WHAM! clips and temporary files.
The training script saves checkpoints under demo/output/ovc/run-512. Add `--resume` to continue an interrupted run.
The published JSON adds the native-512.json measurements under native_cpu_stream.
The native timing script requires macOS 15 or later and the command line tools.
It compares the first 1,004 reconstructed hops with PyTorch. It excludes enrollment and five warmup calls.

For a full training run, supply a directory containing LibriSpeech/train-clean-360, LibriSpeech/test-clean, wham_noise/tr and wham_noise/tt.
The full-data option reads individual audio files on demand. The following commands describe an untested large run.
They keep the pilot's 48 evaluation mixtures per run, drawn from the larger corpus.

```sh
python demo/train_ovc.py --full-data /path/to/corpora --device cuda --steps 1000000
python demo/ovc_baseline.py --full-data /path/to/corpora
python demo/evaluate_ovc.py --full-data /path/to/corpora --steps 1000000
```
