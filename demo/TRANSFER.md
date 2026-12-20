# Can fine-tuning VoxLock preserve other speakers?

[Listen to the same play before and after training](../docs/transfer.html) · [Review the individual scores](../docs/results/transfer.json)

## Results

Keep the original weights. The paper's objective improved clean-speech reconstruction but weakened selective muting.

| Direct test during simultaneous speech | Pretrained | Fine-tuned |
|---|---:|---:|
| Mean signal-to-distortion ratio | 7.23 dB | 7.75 dB |
| Median selected voice reduction | 25.04 dB | 20.03 dB |
| Median other voice loss | 0.99 dB | 1.38 dB |
| Mute passes | 22/32 | 19/32 |
| Two-way selection passes | 28/32 | 28/32 |

We measured 67.78 seconds of simultaneous speech across the 32 clips.
On 16 clips without the target, median loss of the other voice rose from 0.44 to 1.25 dB.
Without the target, the goal of preserving speech can conflict with removing background noise.

| One-second helper on stadium mixes | Pretrained | Fine-tuned |
|---|---:|---:|
| Median selected voice reduction | 17.05 dB | 14.55 dB |
| Median other voice loss | 2.36 dB | 2.45 dB |
| Median crowd loss | 2.84 dB | 3.46 dB |
| Mute passes | 5/12 | 4/12 |

The first table measures the raw separator on two voices. The second measures the complete offline helper on different clips.
The player uses a separate 13-second scene. None of these measurements establish how many words remain audible.

## What changed

We used Com-Mute’s [VoxLock v2 weights](https://huggingface.co/arbazsiddiqui/voxlock) and kept the original speaker encoder and recurrent layers fixed.
The model estimates the selected voice. Its final five projections predict complex masks for different frequency bands.
We copied their 527,364 parameters from ONNX into PyTorch and trained those parameters only.
We put the updated parameters back into a separate copy of the ONNX graph.
The installed extension and native helper still use the original weights.

[Østergaard et al.](https://arxiv.org/html/2606.23332v1) supplied the mixture recipe and the loss in equations 3–5.
We subtracted the estimated voice from the input and scored the result against clean remaining speech.
When the other voice was absent, we trained the model to produce silence.
We used three-second voice references because the pretrained encoder expects that length.
We retained VoxLock’s architecture. The separate [OVC pilot](OVC.md) tested the paper’s network design.

## Data and controls

- Training used 96 three-second mixes from four LibriSpeech readers.
  We independently dropped each voice with probability 0.1 and mixed in WHAM! noise.
  AdamW took 96 updates in batches of eight. The learning rate started at 0.0005 and decayed linearly.
- Validation used 16 overlap mixes with two different readers and separate noise clips.
  We chose the lowest validation loss from eight epochs before scoring the test readers.
- The final test used eight other readers and test noise. We used the same 32 overlap clips as the OVC pilot.
  We switched the selected voice on each clip using an independent passage.
  Another 16 clips tested the effect when the selected speaker was absent.
  The splits apply to this experiment. We cannot exclude prior exposure during upstream pretraining.
- For simultaneous speech, we kept 20 ms windows where each voice exceeded 1% of its own clip-average power.
  A mute pass requires at least 15 dB target reduction with at most 3 dB loss for the other speaker.
  A selection pass requires over 3 dB more reduction for the selected voice in both directions.
- The direct test uses the same cached features for both models without the helper's extra volume and identity checks.
  We stored features at half precision. The tests compare reconstructed samples against full ONNX inference.
  We also ran both complete graphs through the one-second helper offline on 12 stadium mixes and a listening example.
  The stadium test requires every other voice to stay within the 3 dB limit.

This is a small offline experiment. The clips reuse recorded speech. We did not test live broadcasts or change captions.

## Reproduce

Follow the [pilot setup](OVC.md#reproduce-the-local-pilot) through audio preparation, including the original Com-Mute demo fixtures.
Install ONNX 1.17.0 in the experiment environment. The frozen feature files take about 2.7 GiB.
Run these commands from the repository root.

```sh
python demo/prepare_ovc.py
python demo/transfer_features.py
python demo/train_transfer.py
python demo/check_transfer.py
python demo/evaluate_transfer.py
python demo/transfer_helper.py
python demo/build_demo.py --transfer
```

Epoch eight gave the lowest validation loss. The maximum sample difference between the cached pretrained output and ONNX was 0.000021 or less.
The published report combines scores.json with helper.json under the helper key.
The scripts save local checkpoints, scores and audio under demo/output/transfer/.
The candidate graph depends on the existing enrollment model.
See the [model notice](../native/NOTICE), [license](../native/LICENSE.voxlock) and [audio credits](../README.md#audio-credits).
