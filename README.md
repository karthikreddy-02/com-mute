# Com-Mute for Brave

Com-Mute listens to one tab and assigns numbers to voices as people speak.
Select **Mute** next to a voice to silence the tab when that voice returns.

**This is an experimental turn-based mute.** When speakers overlap, the mute also cuts the other voices, crowd and music.
The first words can come through before recognition. Short turns may escape detection.
The extension does not reconstruct, replace or generate voices.

![The Brave popup shows Voice 3 speaking with the mute active](docs/brave-voice-3.png)

*Brave test with four synthetic voices. Voice 3 has the mute active.*

## Set up

Use a recent desktop version of Brave. The extension runs locally without a Python server, API key or GPU.

1. From a fresh checkout, run `./scripts/setup-model.sh` once. This downloads and verifies a 22 MB speaker model.
2. Open `brave://extensions`. Turn on **Developer mode** and select **Load unpacked**.
3. Select the [extension](extension) folder. If you loaded it earlier, click **Reload** on its card.
4. Play an unmuted video. Open Com-Mute from the extensions menu and click **Start listening**.

The setup script uses `curl`, `shasum` and a POSIX shell. It checks the SHA-256 hash before installing the model.
The older Python prototype in `main.py` and `engine.py` runs separately. The extension never calls it.

## Use the controls

- Let each person speak alone for a few seconds. The highlighted number indicates the current match.
- Select **Mute** beside Voice 3 to mute that voice on future matches. Select **Unmute** to undo it.
- **Mute all** overrides individual choices. Releasing it restores the previous selections.
- **Toggle player captions** uses YouTube's caption control or an existing HTML video subtitle track.
  The player controls language and availability. Captions cover the entire program, including muted turns when available.
- Close the popup to continue watching. Reopen it to change a selection. **Clear voices** starts identification again.
- **Stop listening** releases the tab and clears all voice data. A page load or closing the tab also ends capture.

A voice number applies only to one session. The detector can split one person across numbers or group similar voices.
It tracks up to eight numbers. If a voice gets two numbers, mute both or clear the list.
Crowd noise, crosstalk, rapid speaker changes and music make recognition less reliable.
Protected players can block tab audio. Embedded players can hide caption controls.

## Playback and privacy

Brave routes captured audio to the extension. A direct Web Audio connection sends it back to the speakers.
Com-Mute adds no fixed delay. It waits for a live track and running audio output before reporting success.
If the tab sends no sound for the first six seconds, Com-Mute releases capture. Start again while sound plays.

A separate 16 kHz mono stream feeds a local worker. Silero checks for speech every 32 ms.
ReDimNet compares short audio samples to temporary voice profiles. A new number requires two consistent matches.
The worker can check a known voice after 800 ms. It then uses 1.408-second windows every 512 ms during speech.
Uncertain matches leave the audio on. Each automatic mute expires after 850 ms unless another match renews it.
These intervals describe the algorithm. Actual response times depend on speech and device speed.

The extension keeps recent audio and voice profiles in memory. It never requests a microphone, writes recordings or uploads audio.
It uses the active tab permission for capture and the scripting permission for the caption button.
The models run on one worker thread. Stop listening when finished to release those resources.

## Verification

Run the unit tests with Node.js 22.

```sh
node --test tests/*.test.cjs
```

For the optional browser tests, make Playwright available to Node and install Brave.
Set `BRAVE_PATH` if Brave uses a different executable path from the macOS default.
The tests use a disposable profile, a local test video and disabled hardware audio output.
They require a recent Brave version with the `Extensions.triggerAction` browser protocol command.

```sh
node tests/brave.cjs
# Add a four-voice test on macOS with say and ffmpeg.
node tests/brave.cjs --voices
```

The first test measures audio after the volume control. It checks playback, captions, popup state, recovery, restart and navigation.
The optional test plays four synthetic voices, selects Voice 3 and plays different words in a new order.
It checks the output level and voice numbers. These samples do not establish accuracy on live broadcasts.

In a local test, the detector recognized all four returning voices.
The test sampled sound every 100 ms. It measured 22 muted samples out of 37 during Voice 3's second turn.
No other turn triggered a mute. An earlier test through a synthetic video stream assigned a returning voice another number.
Different devices, voices and audio processing can change the results.

## Model and runtime sources

- [Silero VAD v6.2](https://github.com/snakers4/silero-vad/tree/v6.2) supplies the bundled speech detector. [License](extension/licenses/silero-vad.txt)
- [ONNX Runtime Web 1.19.2](https://www.npmjs.com/package/onnxruntime-web/v/1.19.2) supplies the bundled WebAssembly runtime. [License](extension/licenses/onnxruntime.txt)
- [ReDimNet](https://github.com/IDRnD/ReDimNet) supplies the speaker model architecture. [Upstream license](extension/licenses/redimnet.txt)
  The [setup script](scripts/setup-model.sh) fetches the [OpenVoiceOS ONNX export](https://huggingface.co/OpenVoiceOS/redimnet-b2-vox2-onnx/tree/5127cc45350579cafea037f82634c2be04ca712d) separately.
