# Com-Mute for Brave

Select **Mute** once next to a voice. Com-Mute keeps that choice through pauses and swipes in YouTube Shorts.
It reduces **one voice** in a playing tab, even when two people speak together.
The experimental filter also affects some of the crowd and other voices.
It can leave words audible. It does not generate replacement speech.

For stronger muting, select **Strict mute**. This silences both channels when Com-Mute detects the selected voice.
You also lose overlapping speech, music and crowd noise during those moments. Missed speech can still get through.
Select **CC for muted voice** for local English captions. The two settings work independently.

**[Hear the optional wider filter in Brave](docs/pipeline.html)**. Select **First overlap** and switch between the two filters.
Listen for Voice 2 while Com-Mute reduces Voice 3. [See the conversion tests and limits](demo/PIPELINE.md).

[Why does the wrong speaker get quieter?](demo/IDENTITY.md) We tested a second speaker check on the same audio.
The comparison runs offline. The installed filter still uses the original speaker check.

[Can four parallel estimates protect the other three voices?](demo/FOUR_VOICES.md)
Protection reduced the damage to other voices. Only 3 of 96 mute choices passed during four-way overlap.
The current filter passed 5 of 96 on the same audio.

**[Listen to a four-voice test](docs/listen.html)**. Download the HTML file and open it locally.
Select **Preview Voice 3**. Press **Play** and compare **Regular**, **0.77 seconds**, **1 second** and **Ideal**.
The page contains the real extension output and works offline. The ideal mix uses the separate source recordings.

**[Compare two offline experiments](docs/cancellation.html)** with the same four readers.
Try **Lookahead** and **Trained** during the first overlap. [Read the results](demo/CANCELLATION.md).
Brave now offers Lookahead. The separately trained filter remains an offline experiment.

**[Listen to the neural mask experiment](docs/neural.html)**. Compare Regular, Direct and Guided on the same recording.
[Read the offline results](demo/NEURAL_MASK.md).

[Compare the paired training experiment](docs/paired.html) and [check the speaker selection results](demo/PAIRED_MASK.md).

[Hear the own-voice cancellation pilot](docs/ovc.html) and [read the paper comparison](demo/OVC.md).
This offline experiment tests which speaker gets quieter when two people talk together.

[Compare VoxLock before and after fine-tuning](docs/transfer.html) and [see the overlap tests](demo/TRANSFER.md).

![The Brave test shows four voices with the filter on Voice 3](docs/brave-lookahead.png)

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

For browser matching alone, run `./scripts/setup-model.sh` and follow steps 2 through 4.
Without the helper, a match silences the whole tab while that person speaks.
The older Python prototype in `main.py` and `engine.py` runs separately.

### Optional local English captions

Install [whisper.cpp](https://github.com/ggml-org/whisper.cpp) with `whisper-cli` on your path.
We tested the Homebrew version 1.9.2. From this directory, run the following commands.

```sh
./scripts/setup-captions.sh
./scripts/install-brave.sh
```

The first script downloads and verifies the [148 MB English model](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.en.bin).
The second script sets up the helper with that model. Reload Com-Mute at `brave://extensions`.
Leave the player's own captions off if you want only the muted voice.

## Select a voice

1. Wait for the commentator to speak alone for about three seconds. Look for the highlighted voice number.
2. Set **Lookahead** to **1 second** for faster voice checks. Leave it off for regular playback.
3. Select **Mute** next to the voice number. You can close the popup.
4. Select **Unmute** to hear that voice again or choose another person.

On YouTube Shorts, the same person stays selected when you swipe away and back.
Other Shorts can have different speakers. Com-Mute keeps the original voice sample across swipes.
**Mute all** and **Unmute all** leave your voice choice in place.
Leaving Shorts or selecting **Stop listening** clears the choice and the samples.

Numbers apply to the current session. A short sample or overlapping voices can cause an incorrect match.
If the wrong person gets quieter, select **Unmute**, then **Clear voices**. Wait for a clearer sample.
The detector can group similar voices or give one person several numbers. It stores up to eight numbers.
While the helper filters the audio, the list stays fixed.

| Control | Effect |
| --- | --- |
| **Mute** | Keeps reducing one voice until you select **Unmute** or end the session. |
| **Strict mute** | Silences the whole mix on a match. This also silences other speakers during overlap. |
| **Wider filter** | Keeps more high frequencies for voice matching. It can reduce other voices too. Starts off each session. |
| **CC for muted voice** | Shows delayed English captions for speech the helper attributes to your selected voice. |
| **Lookahead** | Delays the picture and sound by 0.77 seconds or 1 second while filtering. Starts off each session. |
| **Mute all** | Silences the whole tab until you release it. Preserves the other settings. |
| **Toggle player captions for all** | Switches existing YouTube captions or an HTML subtitle track on or off. |
| **Stop listening** | Ends capture, closes the helper and clears temporary voice data. |

The player controls its own caption availability and language. Local captions work independently of those tracks.
Protected content can block audio capture. Some embedded players hide caption controls.

### Strict mute and local captions

Both options start off each session. The helper estimates the selected voice before Com-Mute changes playback volume.
Strict mute uses the energy of that estimate. It covers up to 40 ms of buffered audio before a match.
It also bridges gaps of up to 240 ms. It fades the mix at each edge to avoid clicks.
With a one-second delay, it releases after 80 ms if the estimated voice stays faint for the next 240 ms.
Keep Strict mute off when you want to hear overlapping speakers.

Com-Mute sends only the estimated voice to the local caption model after another speaker check.
It groups up to four seconds of audio at a time. Expect several seconds of delay.
The recognizer can miss words, make mistakes or include another speaker. It skips some phrases when busy.
Captions appear over the video and disappear when you unmute, change Shorts or disable them.
Captions need the helper. They stop if the browser switches to backup matching.
The model uses additional CPU while enabled. Com-Mute keeps the audio and text in memory only.

## How Lookahead works

The Mac helper stores 40 ms blocks of the selected voice estimate.
It checks each interval using up to 320 ms of earlier audio plus upcoming audio.

| Lookahead | Time between checks | Upcoming audio | Helper queue | Processing time allowance |
| --- | ---: | ---: | ---: | ---: |
| 0.77 seconds | 320 ms | 640 ms | 640 ms | 128 ms |
| 1 second | 80 ms | 800 ms | 840 ms | 160 ms |

An 80 ms interval between checks does not guarantee detection within 80 ms.
The one-second option gives the helper more time to finish each check before playback.
If a check runs late, the filter removes less sound. A new check replaces a stale one.

Com-Mute keeps the original video playing. It displays delayed frames over the largest playing video in the main page.
It queues up to 26 or 34 frames respectively, at up to 1280 × 720 and about 30 frames per second.
The frames never go to the helper. The extension does not save them or upload them.
**Unmute** and **Stop listening** remove the delayed picture. Switching modes can repeat or skip a short interval.
The longer delay checks identity four times as often. This can increase battery use. We have not measured it.

Lookahead needs a visible video. Use regular mode for audio-only tabs, embedded frames or picture-in-picture.
Native video fullscreen, protected players and some page layouts can block the delayed picture.
After a Shorts swipe, the delayed picture needs time to fill its queue on the new player.
Com-Mute keeps the audio filter running and retries the picture connection during this change.
When the delayed video is unavailable, Com-Mute switches to regular mode and keeps the same voice selected.
It draws visible native WebVTT subtitles on the delayed frames with basic styling.
Player menus and custom captions, including YouTube's, can appear ahead of the delayed picture.

## Playback and privacy

Com-Mute requests one tab through Brave. It never requests the microphone.
It sends the original stereo signal to the speakers while recognition starts.
If the tab sends no audio for six seconds at startup, Com-Mute releases the tab.
Start again while the video plays with sound. Closing the tab or leaving the feed ends capture.

Silero checks speech every 32 ms. ReDimNet compares temporary voice profiles using 16 kHz mono samples.
It checks familiar speakers after 800 ms and uses 1.408-second windows every 512 ms for longer speech.
Two matching windows can create a new number. The worker keeps up to three seconds of matching speech per number.
If a sample is short, the extension repeats it to fill three seconds.
**Mute** starts the local helper. It receives the selected sample and 40 ms blocks of mono tab audio.
VoxLock estimates the selected speaker. A second voice check limits subtraction when the estimate resembles another speaker.
The helper converts 48 kHz audio to 16 kHz for VoxLock. It converts only the voice estimate back to 48 kHz.
Conversion and separation take 25.25 ms of the playback buffer by default. The wider filter uses 40 ms.
The helper clears its recent audio history after 320 ms of silence or a swipe. It keeps the selected sample.
The extension aligns the estimate and subtracts it from both original channels. Stereo differences remain.
If the estimate accounts for almost all the center audio, Com-Mute fades out the small remainder.
It plays the original sound for late blocks.
The cutoff is 15 late estimates within two seconds or eight outstanding blocks.
In regular mode, the 128 ms buffer delays sound relative to video. Your device can add more delay.

If Lookahead loses the picture, Com-Mute tries regular mode. If regular mode fails, it tries again twice.
While the helper starts or recovers, the browser silences the whole tab when it recognizes the selected speaker.
This backup can miss the first words and cut other voices during overlap.
If recognition stalls, the browser restores volume after 850 ms. Your voice choice stays active.
Open the popup to check for a warning.

The extension and helper keep audio in memory. They never upload or save it.
Only the explicit developer comparison below saves the public test output.
Filtering uses the CPU. We did not measure battery drain. Select **Stop listening** when finished.

## What the tests show

The [audio conversion comparison](demo/PIPELINE.md) covers the updated helper.
The earlier results below used the previous filter.

### Does a one-second delay help?

We measured the [same public audio across three modes](docs/results/delays.json) with Strict mute off.
These offline checks use the same voice sample and separator output. They exclude browser timing and missed deadlines.

| Median reduction | Regular | 0.77 seconds | 1 second |
| --- | ---: | ---: | ---: |
| Selected voice during overlap | 11.48 dB | 16.55 dB | 17.05 dB |
| Other voices during overlap | 2.47 dB | 3.24 dB | 2.36 dB |
| First 240 ms of the selected speaker | 21.04 dB | 32.16 dB | 32.16 dB |
| First 240 ms of another speaker | 0.43 dB | 0.43 dB | 0.24 dB |

Larger reductions help for the selected voice. Smaller reductions preserve other voices.
We reused 12 short overlap mixes with two to four readers and a crowd.
Four more clips alternated readers every 1.2 seconds without inserting silence.
We checked eight changes to the selected speaker and eight changes back.
The measurements use waveform coefficients. They do not measure the exact time of detection or count intelligible words.

The one-second delay helped slightly on the overlap clips. Both delays gave the same median result at selected speaker starts.
The one-second option reduced the selected voice more in seven of the twelve overlap clips.
One overlap clip still gave only 3.22 dB of target reduction.
In one transition the next reader lost 14.28 dB during the first 240 ms.
These small tests do not show reliable isolation on live broadcasts.

### Strict mute with captions

In Brave we selected reader 2277 once and enabled both new settings.
The reader's three clips lost 40.29, 46.05 and 40.13 dB of total signal level.
The other reader lost 0.01 dB. **Unmute** restored the original level.
Captions appeared for all three selected clips and none for the other reader.
We checked expected keywords and visibility. This test does not establish word accuracy.

We repeated the test with a one-second delay and replaced the video player during a simulated swipe.
The three selected clips lost 40.21, 46.54 and 39.31 dB. The other reader kept the original level.
The delayed picture returned on the new player. Captions appeared for all three selected clips.

With four readers and crowd noise, we enabled Strict mute, Lookahead and local captions together.
The selected Voice 3 lost 48.45 dB. Voices 2 and 4 lost 59.23 and 58.66 dB.
Voice 1 lost 3.47 dB and the crowd lost 13.56 dB.
We used the waveform comparison below. Strict mute removed much of the other commentary during overlap.
Use regular mute with captions if keeping other speakers audible matters more.

In a separate check on the [ESPN Short](https://www.youtube.com/shorts/1qxxV-Okf4w), we selected Voice 1.
No caption appeared during the first 11 seconds after selection.
Captions appeared after we swiped away and returned to the opening of the clip.
We checked visibility without saving the transcript. We could not verify the speaker or wording.

### One click across Shorts

We tested the one-second delay on a [public ESPN Short](https://www.youtube.com/shorts/1qxxV-Okf4w) in signed-out Brave.
On the first attempt, a swipe kept the voice selected but lost the delay.
After the fix, we checked the delayed picture before the swipe, on the next Short and after returning.
The selection and delay stayed active. The test saved no broadcast audio or video.
This check covered playback and the controls. We did not have separate recordings to measure speaker removal.

We opened a [public NBA on ESPN Short](https://www.youtube.com/shorts/1qxxV-Okf4w) in a temporary, signed-out Brave profile.
We selected Voice 1, closed the popup, swiped to another Short and returned.
Com-Mute kept Voice 1 selected and the helper kept running. One of 496 blocks arrived late.
We measured changes to the whole soundtrack during three 4.2-second intervals on the original Short.
The level fell by 1.44 and 1.40 dB before the swipe and 20.85 dB after returning to the beginning.
These intervals contained different audio. They cannot tell us how much of one speaker remained.
We saved no YouTube audio or video.

On [another NBA highlight](https://www.youtube.com/shorts/we24DmRJPos), Com-Mute offered no voice within 15 seconds.
If it cannot recognize a voice, you cannot select that person.

For a controlled test, a local page simulated the Shorts feed using public LibriSpeech recordings.
We selected reader 2277 once. The page played two other clips from that reader and repeated the first clip.
We also changed the video element, played another reader and switched **Mute all** on and off.
We measured total output energy relative to input energy for each separate clip.

| Playback | First run | Second run |
| --- | ---: | ---: |
| Selected reader, clip A | −32.68 dB | −30.99 dB |
| Another reader | −0.01 dB | −0.01 dB |
| Selected reader, clip B | −32.25 dB | −33.45 dB |
| Selected reader, clip A again | −32.89 dB | −33.59 dB |
| Clip A after **Unmute** | 0.00 dB | 0.00 dB |

This test measures speech with one person at a time. A mixed soundtrack is harder.
The [Shorts test](tests/shorts.cjs) checks for at least 15 dB of reduction on each return.
It allows the other reader to lose up to 1 dB.

### Four voices and crowd noise with Strict mute off

Four LibriSpeech readers spoke separately first. We selected Voice 3 in the popup.
For the next 13 seconds, the extension received one combined track with stadium noise.
Voice 3 spoke over the other readers in two intervals. The helper had no separate input tracks.
The browser test recorded the signal after the extension volume control, before hardware playback.

| Source | [Regular](docs/results/regular.json) | [0.77 seconds](docs/results/lookahead.json) | [1 second](docs/results/one_second.json) |
| --- | ---: | ---: | ---: |
| Voice 1 | −0.24 dB | −0.17 dB | −0.15 dB |
| Voice 2 | −2.60 dB | −4.59 dB | −5.02 dB |
| **Voice 3** | **−15.42 dB** | **−25.59 dB** | **−24.49 dB** |
| Voice 4 | −0.59 dB | −0.61 dB | −0.60 dB |
| Crowd | −3.49 dB | −3.71 dB | −3.36 dB |

Lookahead reduced Voice 3 more in this comparison. It also reduced Voice 2 more.
We fitted the five original waveforms to each aligned recording by least squares.
The table shows 20 log10 of each absolute coefficient. These numbers do not measure intelligibility.
The regular filter reduced waveform error against the ideal mix by 6.35 dB.
The shorter delay reduced error by 6.76 dB. The longer delay reduced it by 6.24 dB.
Each run learned the voices again. Timing and the chosen reference affect results.
An [earlier Lookahead run](docs/results/lookahead-first.json) reduced Voice 3 by 24.89 dB and Voice 2 by 3.83 dB.
A later attempt timed out and restored the original audio. We then made the extra speaker check nonblocking.

In all three modes we forced the helper to stop while the popup was closed.
Com-Mute restarted the helper with the same selection. When we hid the video, Lookahead switched to regular mode.
In the shorter Lookahead run the flash preceded the tone by 25 ms.
With one second selected, the flash arrived after 1,079 ms and the tone after 1,062 ms.
The helper returned 488 blocks without a late estimate in that test.
In an earlier one-second run with Strict mute and local captions on, 10 of 424 estimates arrived late.
The selected speaker lost 48.63 dB. Voices 2 and 4 lost 61.66 and 42.21 dB.
We recommend leaving Strict mute off for overlapping commentary.

An earlier Lookahead test processed 1,766 blocks over 70.6 seconds. Twelve estimates arrived late.
A synthetic flash appeared 27 ms before the tone at the start and 21 ms before it near the end.
These checks compare the displayed canvas with the browser audio signal. Hardware can add more delay.
See [earlier regular filter tests](docs/results/brave.json) for comparison.

In four additional two-speaker tests, the helper reduced the target by 8.75 to 28.77 dB during overlap.
The other speaker lost 0.18 to 3.79 dB. These small, constructed tests do not establish live sports accuracy.
The Mac helper took 22.54 ms per 40 ms block at the median and 24.48 ms at the 95th percentile.
These times exclude browser capture, transport, startup and playback.
See the [helper measurements](docs/results/scores.json) and [additional pairs](docs/results/pairs.json).

### YouTube playback

We also tried a [public SportsCenter video](https://www.youtube.com/watch?v=0jVnDR31FTs) in temporary, signed-out Brave profiles.
During an 18-second Lookahead check, the video played with sound and the overlay matched the player dimensions.
Turning off the filter removed the overlay and playback continued. This check preceded the nonblocking update and WebVTT rendering.
In an earlier regular filter test, playback reached 43.8 seconds with the popup closed.
The next check showed a YouTube player error. The same player error occurred after 42 seconds without the extension.
In a separate run alongside another browser test, the filter stopped early and original audio continued.
We changed the regular filter to tolerate short delays after those earlier YouTube checks.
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
# Four synthetic speakers, backup matching, macOS say and ffmpeg
node tests/brave.cjs --voices
```

For the overlap comparison, install the helper first. Install ffmpeg and run these commands from the repository root.
The preparation script downloads about 53 MB of public test data. It verifies both hashes.
The browser test also checks Unmute and automatic recovery after a forced helper error.

```sh
python="$HOME/Library/Application Support/Com-Mute/venv/bin/python"
"$python" -m unittest discover -s demo -p 'test_*.py'
"$python" demo/prepare.py
"$python" demo/compare.py demo/output/sources
"$python" demo/check_pairs.py demo/output/sources
"$python" demo/compare_delays.py
node tests/brave.cjs --shorts
# Optional. Requires whisper-cli and the local English model.
node tests/brave.cjs --shorts --voice-cc
node tests/brave.cjs --shorts --one-second --voice-cc
node tests/brave.cjs --filter --lookahead --voice-cc
"$python" demo/score_brave.py --strict
node tests/brave.cjs --filter --one-second --voice-cc
"$python" demo/score_brave.py --strict
node tests/brave.cjs --filter
"$python" demo/score_brave.py
node tests/brave.cjs --filter --lookahead --soak
"$python" demo/score_brave.py --lookahead
node tests/brave.cjs --filter --one-second
"$python" demo/score_brave.py --one-second
# Optional. Check both conversion settings while a voice stays selected.
node tests/brave.cjs --filter --one-second --wide
"$python" demo/score_brave.py --one-second
# Optional. Replace the local listening page with your own measured run.
"$python" demo/build_demo.py --one-second
```

The scripts save audio and scores in `demo/output/`. The strict test measures loss of overlapping speech separately.
The regular and Lookahead comparisons require at least 6 dB of target reduction.
It also checks the other tracks, the difference between tracks and the error against the ideal mix.
Omit `--soak` to skip four additional playback cycles with the popup closed.

## Audio credits

- [LibriSpeech dev-clean](https://www.openslr.org/12/) by Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur supplies the speech.
- [Austria versus Sweden football crowd](https://commons.wikimedia.org/wiki/File:WWS_FootballAustriavs.Sweden.ogg) by Work With Sounds / Torsten Nilsson supplies the stadium recording.
- Both sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We trimmed, resampled, adjusted and mixed excerpts.
  We also processed one mix through the filter. [Test sources and timings](demo/compare.py)

## Model and runtime sources

- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) runs the optional English [Whisper](https://github.com/openai/whisper) model locally.
  The [caption setup script](scripts/setup-captions.sh) verifies the model checksum before installation.

- [VoxLock](https://github.com/arbazsiddiqui/voxlock) supplies the [v2 enrollment and streaming models](https://huggingface.co/arbazsiddiqui/voxlock/tree/1df3074af3359070ec1c08d9627f3a28d711b9b9).
  See the [Apache 2.0 license](native/LICENSE.voxlock) and [attribution](native/NOTICE). The setup script downloads the weights separately.
- [Silero VAD v6.2](https://github.com/snakers4/silero-vad/tree/v6.2) supplies the bundled speech detector. [License](extension/licenses/silero-vad.txt)
- [ONNX Runtime Web 1.19.2](https://www.npmjs.com/package/onnxruntime-web/v/1.19.2) supplies the bundled WebAssembly runtime. [License](extension/licenses/onnxruntime.txt)
- [ReDimNet](https://github.com/IDRnD/ReDimNet) supplies the speaker model architecture. [Upstream license](extension/licenses/redimnet.txt)
  The [setup script](scripts/setup-model.sh) fetches the [OpenVoiceOS ONNX export](https://huggingface.co/OpenVoiceOS/redimnet-b2-vox2-onnx/tree/5127cc45350579cafea037f82634c2be04ca712d) separately.
