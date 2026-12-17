# Can we mute Voice 3 more completely?

[Download the offline listening test](../docs/cancellation.html) and open it in your browser.
Press **Play**, then switch between **Current**, **Lookahead** and **Trained**.
**Ideal** plays the original tracks without Voice 3.

**Lookahead was the most promising option for selective muting.** It can still leave words audible.
Brave now includes a streaming version of Lookahead. The trained filter remains an offline experiment.

## What changed

All methods start with the same frozen VoxLock estimate of the selected voice.
The user supplies one voice sample. No method needs to know how many other people will speak.

- **Current** runs the Mac helper offline with its usual voice checks and subtraction.
- **Lookahead** checks identity every 320 ms using up to 960 ms of speech.
  It can use 640 ms from the start of each interval. It then subtracts the selected voice.
- **Trained** uses the same identity checks as Lookahead. It learns how to retain the other sounds from example mixes.
  It predicts a complex gain for each frequency bin and applies that gain to the original mix.
  The training target includes the other voices and the stadium crowd.

The [own-voice cancellation paper](https://arxiv.org/html/2606.23332v1) inspired the training target.
We built a small model on top of the existing separator. We did not reproduce the paper's network.
The model groups bins by relative volume, phase, frame energy and speaker similarity.
It fits a gain for each group by least squares. Sparse groups share information.

## What we heard and measured

We tested 18 three-second mixtures with seven readers outside the training group.
Twelve clips contained overlapping speech. Three omitted the selected speaker. Three contained only that speaker and the crowd.
One person could appear in several clips. These short tests reuse recordings.

The table summarizes the 12 overlap clips. Higher target reduction helps. Lower losses elsewhere help.

| Method | Median target reduction | Median loss across other voices | Median crowd loss |
| --- | ---: | ---: | ---: |
| Current | 11.5 dB | 2.5 dB | 2.4 dB |
| Lookahead | **14.7 dB** | 2.6 dB | 2.9 dB |
| Trained | 11.1 dB | 2.4 dB | 2.7 dB |

Lookahead reduced the selected voice more than Current in 10 of 12 clips.
It reduced that voice more than Trained in all 12. In one four-speaker clip, Lookahead achieved only 4.56 dB.
Removing the identity check entirely gave 17.5 dB of median reduction, but damaged other sounds.
When the selected person was absent, that method had the largest median error.

The separate 13-second listening test gives a more favorable example.
Voice 3 lost 15.09 dB with Current, 24.25 dB with Lookahead and 18.54 dB with Trained.
The [Brave comparison](../docs/listen.html) includes tab capture and uses samples from live voice discovery.
This offline comparison gives each method the same three-second sample directly.

## Did the added context matter?

We first compared the learned filters with Current. Trained came closer to the ideal waveform in 16 of 18 clips.
We then gave subtraction the same identity checks. Lookahead came closer than Trained in 10 of 18 clips.
These follow-up comparisons use the same test recordings.

For each method we also ran the identity check using only preceding speech.
Allowing upcoming speech reduced waveform error in 13 of 18 clips for subtraction and 14 of 18 for trained filtering.
Both trained versions learned from the same 48 mixtures with their respective identity checks.
The signal analysis still uses short audio windows. The 640 ms figure describes the maximum preview for identity checks.
It excludes processing and playback time. A live implementation would need to keep video and audio synchronized.

We fit the original source waveforms jointly to each output. Gain is 20 log10 of each absolute coefficient.
The other-voice median pools the individual tracks across clips. These gains do not measure how many words listeners understand.
Relative error is 20 log10 of the waveform error norm divided by the ideal waveform norm. Lower values indicate less error.
See the [measurements for each clip](../docs/results/cancellation.json).
The helper checks identity asynchronously, so its results can vary slightly between runs.

## Reproduce

Use the [Mac setup](../README.md) and ffmpeg. The scripts use public audio and run offline after download.
They write experiment files under `demo/output/cancel/`. They do not change the installed helper.

```sh
python="$HOME/Library/Application Support/Com-Mute/venv/bin/python"
"$python" demo/prepare.py
"$python" demo/compare.py demo/output/sources
"$python" demo/cancel_data.py
"$python" demo/evaluate_cancel.py
"$python" demo/build_demo.py --cancel
"$python" -m unittest discover -s demo -p 'test_*.py'
```

The first two commands prepare the four-voice recording. Skip them if the original demo files already exist.
The data script verifies a 64 MiB prefix of LibriSpeech test-clean and selects eight readers for this custom training split.
We use dev-clean readers for evaluation. This is a project experiment, not a LibriSpeech benchmark.
The training and evaluation clips use different intervals from one stadium recording.
The tests do not establish accuracy on a live game, unfamiliar stadiums or broadcast microphones.

[LibriSpeech](https://www.openslr.org/12/) and the [stadium recording](https://commons.wikimedia.org/wiki/File:WWS_FootballAustriavs.Sweden.ogg)
use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [credits and modifications](../README.md#audio-credits).
