// Measure the real extension output on the public, locally mixed demo only.
// The fixture never reads from the microphone or any other tab.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

async function measureSync(page, audio, delayMs) {
    const start = await audio(`(() => {
        window.heard = null;
        const timer = setInterval(() => {
            if (peak() > 0.06) {
                window.heard = performance.timeOrigin + performance.now();
                clearInterval(timer);
            }
        }, 6);
        setTimeout(() => clearInterval(timer), 2500);
        return performance.timeOrigin + performance.now();
    })()`);
    const [at, shown] = await page.evaluate(async () => {
        const canvas = document.querySelector('canvas[data-com-mute-delay]');
        const ctx = canvas.getContext('2d');
        const now = () => performance.timeOrigin + performance.now();
        const at = now();
        window.flash();
        while (now() - at < 2000) {
            if (ctx.getImageData(50, 50, 1, 1).data[0] > 200) return [at, now()];
            await new Promise(requestAnimationFrame);
        }
        throw new Error('No delayed flash');
    });
    await page.waitForTimeout(250);
    const heard = await audio('window.heard');
    const delta = Math.round(shown - heard);
    console.log('Flash / tone / difference in ms', Math.round(shown-at), Math.round(heard-at), delta);
    assert.ok(heard > start && Math.abs(heard - at - delayMs) < 140 &&
        Math.abs(shown - at - delayMs) < 140 && Math.abs(delta) < 120,
        'Audio and picture timing mismatch');
}

module.exports = async function testFilter({ page, audio, popup, click, until, sleep, openPopup, closePopup, video }) {
    const folder = path.resolve(__dirname, '../demo/output');
    const delayMs = process.argv.includes('--one-second') ? 1000 : process.argv.includes('--lookahead') ? 768 : 0;
    const ahead = delayMs !== 0;
    async function selectDelay() {
        await popup(`(() => {
            const select = document.querySelector('#lookahead');
            select.value = "${delayMs}";
            select.dispatchEvent(new Event('change'));
        })()`);
        await until(() => audio('state().lookaheadMs === ' + delayMs), 'Cannot select delay');
    }
    const strictCC = process.argv.includes('--voice-cc');
    const overlay = () => page.locator('canvas[data-com-mute-delay]').count();
    async function play(name) {
        const wav = fs.readFileSync(path.join(folder, name + '.wav')).toString('base64');
        await page.evaluate(async wav => {
            const source = sound.createBufferSource();
            source.buffer = await sound.decodeAudioData(Uint8Array.from(atob(wav), c => c.charCodeAt(0)).buffer);
            source.connect(sound.destination);
            source.start();
        }, wav);
    }
    await page.evaluate(() => window.osc.stop());
    await sleep(600);
    const target = '#voices li:nth-child(3) .voice-mute';
    for (const [index, name] of ['intro-1', 'intro-2', 'reference', 'intro-4'].entries()) {
        await play(name);
        await sleep(4550);
        const count = await audio('state().voices.length');
        console.log('After', name, 'voice count', count);
        assert.equal(count, index + 1, 'Unexpected voice assignment during enrollment');
    }
    assert.equal(await audio('state().lookaheadMs'), 0);
    if (ahead) await selectDelay();
    const wide = process.argv.includes('--wide');
    assert.equal(await audio('state().wide'), false);
    if (wide) {
        await click('#wide');
        await until(() => audio('state().wide'), 'Cannot enable wider filter');
    }
    if (strictCC) {
        await click('#voice-cc');
        await until(() => audio('state().voiceCC'), 'Cannot enable CC');
        await click('#strict');
        await until(() => audio('state().strict'), 'Cannot enable strict mute');
    }
    await click(target);
    try {
        await until(() => audio('state().filtering'), 'Filter failed to start', 10000);
    } catch (e) {
        console.log(await popup('document.body.innerText'));
        console.log(await audio('state()'));
        throw e;
    }
    assert.equal(await audio('session.filter.wide'), wide, 'Helper chose the wrong converter');
    if (ahead) {
        await until(overlay, 'Missing delayed video');
        assert.equal(await page.locator('canvas[data-com-mute-delay]').getAttribute('data-com-mute-delay'), String(delayMs));
        await measureSync(page, audio, delayMs);
        await page.evaluate(() => {
            const video = document.querySelector('video');
            video.textTracks[0].addCue(new VTTCue(0, video.currentTime + 10, 'Com-Mute test'));
        });
        await click('#captions');
        const captionVisible = () => page.evaluate(() => {
            const canvas = document.querySelector('canvas[data-com-mute-delay]');
            const pixels = canvas.getContext('2d').getImageData(70, 120, 160, 26).data;
            return pixels.some((value, i) => i % 4 === 0 && value > 100);
        });
        await until(captionVisible, 'No native subtitle on delayed picture');
        await click('#captions');
        await until(async () => !(await captionVisible()), 'Subtitle stayed visible after toggle');
    } else {
        assert.equal(await overlay(), 0);
    }
    await audio(`
        window.samples = [];
        window.tap = session.output.createScriptProcessor(2048, 1, 1);
        tap.onaudioprocess = e => samples.push(e.inputBuffer.getChannelData(0).slice());
        session.volume.connect(tap);
        tap.connect(session.output.destination);
        true
    `);
    await sleep(300);
    await play('original');
    if (strictCC) {
        let visible = 0;
        for (let i = 0; i < 56; i++) {
            if (await page.locator('[data-com-mute-cc]').isVisible()) visible++;
            await sleep(250);
        }
        assert.ok(visible > 0, 'No muted voice captions appeared');
    } else {
        await sleep(13600 + delayMs);
    }
    const performance = await audio('[state(),session.filter?.received,session.filter?.late]');
    console.log('After mix', performance);
    assert.equal(performance[0].filtering, true);
    assert.equal(performance[0].filterId, 3);
    assert.equal(performance[0].lookaheadMs, delayMs);
    assert.equal(performance[0].voices.length, 4, 'Overlapping voices changed the list');
    const data = await audio(`(() => {
        session.volume.disconnect(tap);
        tap.disconnect();
        tap.onaudioprocess = null;
        const pcm = new Float32Array(samples.length * 2048);
        samples.forEach((frame, i) => pcm.set(frame, i * 2048));
        return encodePcm(pcm);
    })()`);
    const name = strictCC ? 'strict.f32' : delayMs === 1000 ? 'one_second.f32' : ahead ? 'lookahead.f32' : 'brave.f32';
    fs.writeFileSync(path.join(folder, name), Buffer.from(data, 'base64'));
    if (wide) {
        for (const enabled of [false, true]) {
            await click('#wide');
            await until(() => audio('state().filtering && state().wide === ' + enabled +
                ' && session.filter.wide === ' + enabled), 'Converter switch failed', 10000);
            assert.equal(await audio('state().muteId'), 3);
            assert.equal(await audio('state().lookaheadMs'), delayMs);
        }
        console.log('PASS: switching converters kept Voice 3 selected');
    }
    if (process.argv.includes('--soak')) {
        // Exercise a sustained stream with the popup closed. Do not record these repeats.
        await closePopup();
        const start = await video();
        for (let i = 0; i < 4; i++) {
            await play('original');
            await sleep(13000);
            const status = await audio('[state().filtering, session.filter?.received, session.filter?.late, state().filterError]');
            assert.ok(status[0], status[3] || 'Filter ended early');
            console.log('Filtering, blocks, late, error', status);
        }
        const end = await video();
        assert.ok(end.time - start.time > 50 && !end.paused && !end.muted);
        if (ahead) {
            await sleep(delayMs + 300);
            await measureSync(page, audio, delayMs);
        }
        await openPopup();
        assert.equal(await popup('document.querySelector("#lookahead").value'), String(delayMs));
        assert.equal(await popup(`document.querySelector('${target}').textContent`), 'Unmute');
    }
    await click(target);
    await until(() => audio('!state().filterId && session.dry.gain.value > 0.99'), 'Unmute failed');
    await until(async () => !(await overlay()), 'Delayed video survived Unmute');
    await page.evaluate(() => {
        const tone = sound.createOscillator();
        tone.connect(sound.destination);
        tone.start();
    });
    await until(() => audio('peak() > 0.01'), 'Audio lost after Unmute');
    await until(() => audio('!session.filter && !session.speaking'), 'Filter did not release');
    await click(target);
    await until(() => audio('state().filtering'), 'Cannot restart filter', 10000);
    await closePopup();
    // Force a protocol error in this test's own helper. No other sessions are affected.
    await audio("session.filter.port.postMessage({type:'invalid', pcm:''})");
    await until(() => audio('state().muteId === 3 && !state().filtering && !!state().filterError'),
        'Lost selection after native helper failed');
    await until(async () => !(await overlay()), 'Delayed video survived a helper failure');
    await openPopup();
    await until(() => audio('state().filtering && state().muteId === 3 && !state().filterError'),
        'Failed to resume voice mute', 12000);
    assert.equal(await popup(`document.querySelector('${target}').textContent`), 'Unmute');
    await click(target);
    await until(() => audio('!state().muteId && !state().filterId'), 'Unmute failed after recovery');
    if (ahead) {
        await page.locator('video').evaluate(v => v.style.display = 'none');
        await selectDelay();
        await click(target);
        await until(() => audio('!state().lookaheadMs && state().muteId === 3 && state().filtering'),
            'Failed to keep voice muted after losing the picture', 12000);
        assert.equal(await overlay(), 0);
        await page.locator('video').evaluate(v => v.style.display = '');
        await click(target);
        await until(() => audio('!state().muteId'), 'Cannot unmute regular mode');
    }
    await click('#reset');
    await until(() => audio('!state().voices.length && !state().filterError'), 'Voice reset failed');
    console.log('PASS: Mute, Unmute, helper failure recovery and voice reset');
};
