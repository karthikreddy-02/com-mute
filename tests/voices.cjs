// Optional macOS fixture. Only synthetic speech goes through the real tab capture.
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { mkdtempSync, rmSync } = require('node:fs');
const { tmpdir } = require('node:os');
const path = require('node:path');

function makeClips() {
    const directory = mkdtempSync(path.join(tmpdir(), 'com-mute-voices-'));
    try {
        return ['Daniel', 'Fred', 'Samantha', 'Karen'].map(voice => {
            const filename = path.join(directory, voice + '.aiff');
            execFileSync('say', ['-v', voice, '-o', filename,
                'The ball goes over the line and it looks like we are heading into the final quarter. ' +
                'Here is another chance to win the game before the end of the night.']);
            const pcm = execFileSync('ffmpeg', ['-v', 'error', '-i', filename,
                '-ac', '1', '-ar', '16000', '-f', 'f32le', 'pipe:1']);
            assert.ok(pcm.length > 320000, 'No test audio from ' + voice);
            const samples = new Float32Array(pcm.buffer, pcm.byteOffset, pcm.length / 4);
            const middle = Math.floor(samples.length / 2);
            return [samples.slice(0, middle), samples.slice(middle)];
        });
    } finally {
        rmSync(directory, { recursive: true, force: true });
    }
}

module.exports = async function testVoices({ page, audio, click, until, sleep }) {
    // Simulate a browser without the optional helper. Exercise recurrent
    // matches and the backup path in this throwaway extension instance only.
    await audio("chrome.runtime.connect = () => { throw new Error('No test helper') }; true");
    const clips = makeClips();
    await page.evaluate(() => window.osc.stop());
    await sleep(800);
    for (const [index, id] of [1, 2, 3, 4, 3, 2, 4, 1, 3].entries()) {
        if (index === 4) {
            await click('#voices li:nth-child(3) .voice-mute');
            await until(() => audio('state().voices[2]?.muted'), 'Voice 3 did not stay selected');
        }
        const clip = clips[id - 1][Number(index >= 4)];
        await page.evaluate(samples => {
            const sound = window.sound;
            const buffer = sound.createBuffer(1, samples.length, 16000);
            buffer.copyToChannel(Float32Array.from(samples), 0);
            const source = sound.createBufferSource();
            source.buffer = buffer;
            source.connect(sound.destination);
            source.start();
        }, Array.from(clip));
        const readings = await audio(`(async () => {
            const readings = [];
            for (let i = 0; i < ${Math.ceil(clip.length / 1600)}; i++) {
                readings.push({ id: state().current, gain: session.volume.gain.value, peak: peak() });
                await new Promise(resolve => setTimeout(resolve, 100));
            }
            return readings;
        })()`);
        const ids = [...new Set(readings.map(r => r.id).filter(Boolean))];
        const silent = readings.filter(r => r.gain < 0.01 && r.peak < 0.0001).length;
        console.log('Expected voice', id, 'observed', ids, 'muted samples', silent, '/', readings.length);
        assert.ok(readings.some(r => r.peak > 0.01), 'No voice reached the tab');
        if (index >= 4 && id === 3) {
            assert.equal(await audio('state().muteId'), 3);
            assert.ok(silent >= 5, 'No sustained mute for voice 3');
        } else {
            assert.equal(silent, 0, 'Unexpected mute on voice ' + id);
        }
        assert.ok(ids.includes(id), 'Did not recognize voice ' + id);
        await sleep(850);
    }
    await click('#voices li:nth-child(3) .voice-mute');
    await until(() => audio('!state().muteId'), 'Unmute failed');
    await click('#reset');
    await until(() => audio('state().voices.length === 0'), 'Voice reset failed');
    await page.evaluate(() => {
        const tone = window.sound.createOscillator();
        tone.connect(window.sound.destination);
        tone.start();
    });
};
