# Com-Mute for Brave

Com-Mute can reduce **one voice** in a playing tab, even when two people speak together.
The experimental filter also affects some of the crowd and other voices.
It can leave words audible. It does not generate replacement speech.

**[Listen to a four-voice test](docs/listen.html)**. Download the HTML file and open it locally.
Select **Preview Voice 3**. Press **Play** and switch between **Original**, **Brave filter** and **Ideal mix**.
The page contains the real extension output and works offline. The ideal mix uses the separate source recordings.

**[Compare two offline experiments](docs/cancellation.html)** with the same four readers.
Try **Lookahead** and **Trained** during the first overlap. [Read the results](demo/CANCELLATION.md).
These experiments leave the installed Brave filter unchanged.

![The Brave test shows four voices with the filter on Voice 3](docs/brave-filter.png)

## Install on macOS

The filter uses a small local program that Brave starts on demand. We tested the helper with Python 3.11.
Setup needs Python, a POSIX shell, curl and shasum. It downloads the model files and Python packages once.

1. From the repository root, run `./scripts/install-brave.sh`.
2. Open `brave://extensions` in Brave. Turn on **Developer mode**.
3. Select **Load unpacked** and choose the [extension](extension) folder. For an existing installation, select **Reload**.
4. Play a video with sound. Open Com-Mute and select **Start listening**.

The installer verifies the model hashes. It creates a separate environment in `~/Library/Application Support/Com-Mute`.
It registers only the extension ID for this checkout. Reinstall after moving the extension folder or updating the helper.
[Brave on macOS](https://github.com/brave/brave-core/blob/master/app/brave_main_delegate.cc) reads the shared registration folder
`~/Library/Application Support/Google/Chrome/NativeMessagingHosts`. You do not need Google Chrome.
Run `./scripts/install-brave.sh --remove` to remove the registration. This leaves downloaded files in place.

For voice detection and **Mute turn** alone, run `./scripts/setup-model.sh` and follow steps 2 through 4.
The older Python prototype in `main.py` and `engine.py` runs separately.

## Select a voice

1. Wait for the commentator to speak alone for about three seconds. Look for the highlighted voice number.
2. Select **Filter** next to that number. Close the popup to continue watching.
3. Select **Restore** to hear the original audio and discover new voices. **Clear voices** starts identification again.

Numbers apply to the current session. A short sample or overlapping voices can cause an incorrect match.
If the wrong person gets quieter, select **Clear voices** and wait for a clearer sample.
The detector can group similar voices or give one person several numbers. It stores up to eight numbers.
While the filter runs, the list stays fixed. You can select another existing number.

| Control | Effect |
| --- | --- |
| **Filter** | Reduces one selected voice. Adds 128 ms of audio buffering. Requires the Mac helper. |
| **Mute turn** | Silences the whole tab when a selected person speaks. Also cuts other voices and background sound. |
| **Mute all** | Silences the whole tab until you release it. Preserves the other settings. |
| **Toggle player captions** | Switches existing YouTube captions or an HTML subtitle track on or off. |
| **Stop listening** | Ends capture, closes the helper and clears temporary voice data. |

Filter and Mute turn clear each other. Mute turn can miss the first words or short turns.
The player controls caption availability and language. Com-Mute does not transcribe or separate captions by speaker.
Protected content can block audio capture. Some embedded players hide caption controls.

## Playback and privacy

Com-Mute requests one tab through Brave. It never requests the microphone.
It sends the original stereo signal to the speakers while recognition and the filter start.
If the tab sends no audio for six seconds at startup, Com-Mute releases the tab.
Start again while the video plays with sound. Closing the tab or loading another page also ends capture.

Silero checks speech every 32 ms. ReDimNet compares temporary voice profiles using 16 kHz mono samples.
It checks familiar speakers after 800 ms and uses 1.408-second windows every 512 ms for longer speech.
Two matching windows can create a new number. The worker keeps up to three seconds of matching speech per number.
If a sample is short, the extension repeats it to fill three seconds.
A gap of 160 ms releases a turn mute. The detector retains context across pauses shorter than 384 ms.
A turn mute expires after 850 ms unless another match renews it.

**Filter** starts the local helper. It receives the selected sample and 40 ms blocks of mono tab audio.
VoxLock estimates the selected speaker. A second voice check limits subtraction when the estimate resembles another speaker.
The extension aligns the estimate and subtracts it from both original channels. Stereo differences remain.
It plays the original sound for late blocks. It restores direct playback if the helper fails or repeatedly falls behind.
The cutoff is 15 late estimates within two seconds or eight outstanding blocks.
If the popup was closed, reopen it to see the error.
The 128 ms buffer delays sound relative to the video. Your device can add more delay.

The extension and helper keep audio in memory. They never upload or save it.
Only the explicit developer comparison below saves the public test output.
Filtering uses the CPU. We did not measure battery drain. Select **Stop listening** when finished.

## What the tests show

Four LibriSpeech readers spoke separately first. We selected Voice 3 in the popup.
For the next 13 seconds, the extension received one combined track with stadium noise.
Voice 3 spoke over the other readers in two intervals. The helper had no separate input tracks.
The browser test recorded the signal after the extension volume control, before hardware playback.

| Source | Change in the Brave recording |
| --- | ---: |
| Voice 1 | −0.35 dB |
| Voice 2 | −2.72 dB |
| **Voice 3** | **−15.51 dB** |
| Voice 4 | −0.58 dB |
| Crowd | −3.62 dB |

We aligned the output and fitted the five original waveforms to the recording by least squares.
The table shows 20 log10 of each absolute coefficient. These numbers do not measure intelligibility.
Compared with the original, the recording reduced the waveform error against the ideal mix by 5.96 dB.
The test processed 350 blocks without late estimates. Timing and recognition can vary between runs.
A [repeat run](docs/results/repeat.json) reduced Voice 3 by 15.67 dB and Voice 2 by 4.40 dB.
The [longer test](docs/results/sustained.json) measured reductions of 16.22 dB and 2.94 dB during its first 13 seconds.
We then closed the popup and repeated the mix four times. The video kept playing.
The filter stayed active for 1,660 blocks (66.4 seconds). Four estimates arrived late.
We forced the helper to fail after a restart. The original sound returned and the popup showed the error on reopening.
You can still hear some words from Voice 3 in the listening test.

In four additional two-speaker tests, the helper reduced the target by 8.75 to 28.77 dB during overlap.
The other speaker lost 0.18 to 3.79 dB. These small, constructed tests do not establish live sports accuracy.
The Mac helper took 22.54 ms per 40 ms block at the median and 24.48 ms at the 95th percentile.
These times exclude browser capture, transport, startup and playback.
See the [browser measurements](docs/results/brave.json), [helper measurements](docs/results/scores.json) and [additional pairs](docs/results/pairs.json).

### YouTube playback

We also tried a [public SportsCenter video](https://www.youtube.com/watch?v=0jVnDR31FTs) in temporary, signed-out Brave profiles.
Start left the video playing with sound. With the popup closed, playback reached 43.8 seconds with the filter active.
The next check showed a YouTube player error. The same player error occurred after 42 seconds without the extension.
In a separate run alongside another browser test, the filter stopped early and original audio continued.
We changed the filter to tolerate short delays after those YouTube checks.
We did not record the broadcast. We cannot verify which commentator the filter reduced or by how much.
We have not verified a full live game.

## Reproduce the tests

Use Node.js 22. Make Playwright available to Node for the optional browser tests.
Set `BRAVE_PATH` if Brave uses a different executable path from the macOS default.
Tests use disposable Brave profiles, disabled hardware audio output and a local video.
They check playback, captions, popup state, recovery, restart and navigation.

```sh
node --test tests/*.test.cjs
node tests/brave.cjs
# Four synthetic speakers, turn mute, macOS say and ffmpeg
node tests/brave.cjs --voices
```

For the overlap comparison, install the helper first. Install ffmpeg and run these commands from the repository root.
The preparation script downloads about 53 MB of public test data. It verifies both hashes.
The browser test also checks Restore and automatic recovery after a forced helper error.

```sh
python="$HOME/Library/Application Support/Com-Mute/venv/bin/python"
"$python" demo/prepare.py
"$python" demo/compare.py demo/output/sources
"$python" demo/check_pairs.py demo/output/sources
node tests/brave.cjs --filter --soak
"$python" demo/score_brave.py
# Optional. Replace the local listening page with your own measured run.
"$python" demo/build_demo.py
```

The scripts save audio and scores in `demo/output/`. The browser score check requires at least 6 dB of target reduction.
It also checks the other tracks, the difference between tracks and the error against the ideal mix.
Omit `--soak` to skip four additional playback cycles with the popup closed.

## Audio credits

- [LibriSpeech dev-clean](https://www.openslr.org/12/) by Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur supplies the speech.
- [Austria versus Sweden football crowd](https://commons.wikimedia.org/wiki/File:WWS_FootballAustriavs.Sweden.ogg) by Work With Sounds / Torsten Nilsson supplies the stadium recording.
- Both sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We trimmed, resampled, adjusted and mixed excerpts.
  We also processed one mix through the filter. [Test sources and timings](demo/compare.py)

## Model and runtime sources

- [VoxLock](https://github.com/arbazsiddiqui/voxlock) supplies the [v2 enrollment and streaming models](https://huggingface.co/arbazsiddiqui/voxlock/tree/1df3074af3359070ec1c08d9627f3a28d711b9b9).
  See the [Apache 2.0 license](native/LICENSE.voxlock) and [attribution](native/NOTICE). The setup script downloads the weights separately.
- [Silero VAD v6.2](https://github.com/snakers4/silero-vad/tree/v6.2) supplies the bundled speech detector. [License](extension/licenses/silero-vad.txt)
- [ONNX Runtime Web 1.19.2](https://www.npmjs.com/package/onnxruntime-web/v/1.19.2) supplies the bundled WebAssembly runtime. [License](extension/licenses/onnxruntime.txt)
- [ReDimNet](https://github.com/IDRnD/ReDimNet) supplies the speaker model architecture. [Upstream license](extension/licenses/redimnet.txt)
  The [setup script](scripts/setup-model.sh) fetches the [OpenVoiceOS ONNX export](https://huggingface.co/OpenVoiceOS/redimnet-b2-vox2-onnx/tree/5127cc45350579cafea037f82634c2be04ca712d) separately.
