// Measure the real extension output on the public, locally mixed demo only.
// The fixture never reads from the microphone or any other tab.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

module.exports = async function testFilter({ page, audio, popup, click, until, sleep, openPopup, closePopup, video }) {
    const folder = path.resolve(__dirname, '../demo/output');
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
    const target = '#voices li:nth-child(3) .filter';
    for (const [index, name] of ['intro-1', 'intro-2', 'reference', 'intro-4'].entries()) {
        await play(name);
        await sleep(4550);
        const count = await audio('state().voices.length');
        console.log('After', name, 'voice count', count);
        assert.equal(count, index + 1, 'Unexpected voice assignment during enrollment');
    }
    await click(target);
    try {
        await until(() => audio('state().filtering'), 'Filter failed to start', 10000);
    } catch (e) {
        console.log(await popup('document.body.innerText'));
        throw e;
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
    await sleep(13600);
    const performance = await audio('[state(),session.filter?.received,session.filter?.late]');
    console.log('After mix', performance);
    assert.equal(performance[0].filtering, true);
    assert.equal(performance[0].filterId, 3);
    assert.equal(performance[0].voices.length, 4, 'Overlapping voices changed the list');
    const data = await audio(`(() => {
        session.volume.disconnect(tap);
        tap.disconnect();
        tap.onaudioprocess = null;
        const pcm = new Float32Array(samples.length * 2048);
        samples.forEach((frame, i) => pcm.set(frame, i * 2048));
        return encodePcm(pcm);
    })()`);
    fs.writeFileSync(path.join(folder, 'brave.f32'), Buffer.from(data, 'base64'));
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
        await openPopup();
        assert.equal(await popup(`document.querySelector('${target}').textContent`), 'Restore');
    }
    await click(target);
    await until(() => audio('!state().filterId && session.dry.gain.value > 0.99'), 'Restore failed');
    await page.evaluate(() => {
        const tone = sound.createOscillator();
        tone.connect(sound.destination);
        tone.start();
    });
    await until(() => audio('peak() > 0.01'), 'Audio lost after Restore');
    await until(() => audio('!session.filter && !session.speaking'), 'Filter did not release');
    await click(target);
    await until(() => audio('state().filtering'), 'Cannot restart filter', 10000);
    await closePopup();
    // Force a protocol error in this test's own helper. No other sessions are affected.
    await audio("session.filter.port.postMessage({type:'invalid', pcm:''})");
    await until(() => audio('!state().filterId && session.dry.gain.value > 0.99 && peak() > 0.01'),
        'Audio lost after native helper failed');
    await openPopup();
    await until(() => popup('!document.querySelector("#error").hidden'), 'Missing helper error after reopening');
    assert.match(await audio('state().filterError'), /Original audio/);
    await click('#reset');
    await until(() => audio('!state().voices.length && !state().filterError'), 'Voice reset failed');
    console.log('PASS: Filter, Restore, helper failure recovery and voice reset');
};
