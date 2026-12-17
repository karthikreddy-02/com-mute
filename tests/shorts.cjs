// The host page and all feed URLs are fulfilled locally by tests/brave.cjs.
// Test a single click, three returns, another reader, global mute, and unmute.
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');

module.exports = async function testShorts({ page, audio, popup, click, until, sleep, openPopup, closePopup }) {
    const target = '#voices li:first-child .voice-mute';
    const cc = process.argv.includes('--voice-cc');
    const delayed = process.argv.includes('--one-second');
    const picture = page.locator('canvas[data-com-mute-delay="1000"]');
    const overlay = page.locator('[data-com-mute-cc]');
    const isSelected = () => audio('state().muteId === 1 && state().voices[0].muted && state().filtering');
    const clipA = 'sources/2277-149896-0006';
    const clipB = 'sources/2277-149896-0026';
    async function play(name) {
        const wav = fs.readFileSync(path.resolve(__dirname, '../demo/output', name + '.wav')).toString('base64');
        await page.evaluate(async wav => {
            const source = sound.createBufferSource();
            source.buffer = await sound.decodeAudioData(Uint8Array.from(atob(wav), c => c.charCodeAt(0)).buffer);
            source.connect(sound.destination);
            source.start(0, 0, 3.8);
        }, wav);
    }
    async function reading(name) {
        await audio('inputEnergy = 0; outputEnergy = 0; true');
        await play(name);
        await sleep(delayed ? 5300 : 4550);
        const [input, output] = await audio('[inputEnergy,outputEnergy]');
        console.log('Reader', name, 'dB', (10 * Math.log10(output/input)).toFixed(1),
            await audio('[state().muteId,session.filter?.received,session.filter?.late]'));
        assert.ok(input > 0.01, 'Silent fixture');
        return Math.round(100 * 10 * Math.log10(Math.max(output / input, 1e-12))) / 100;
    }

    await page.evaluate(() => window.osc.stop());
    await sleep(600);
    await play('reference');
    await sleep(4350);
    await until(() => audio('state().voices.length === 1'), 'Missing reference');
    assert.doesNotMatch(await popup('document.body.innerText'), /Mute turn/);
    if (delayed) {
        await popup(`(() => {
            const select = document.querySelector('#lookahead');
            select.value = "1000";
            select.dispatchEvent(new Event('change'));
        })()`);
        await until(() => audio('state().lookaheadMs === 1000'), 'No one-second delay');
    }
    if (cc) {
        assert.ok(await audio('!state().strict && !state().voiceCC'));
        await click('#strict');
        await until(() => audio('state().strict'), 'Cannot enable strict mute');
        await click('#voice-cc');
        await until(() => audio('state().voiceCC'), 'Cannot enable captions');
        // Watch only this fixture's caption events, before the closed shadow
        // root renders them. Never collect actual site captions.
        await audio(`
            window.lines = [];
            const display = showCaption;
            showCaption = (f, message) => {
                if (message.ccError) lines.push(message.ccError);
                if (message.caption && message.cc === f.epoch) lines.push(message.caption);
                display(f, message);
            };
            true
        `);
    }
    await click(target);
    await until(isSelected, 'No active speaker mute', 12000);
    if (delayed) await until(() => picture.isVisible(), 'No delayed picture');
    if (cc) {
        console.log('Voice options', await audio('[state().optionError,session.filter.ccReady]'));
        await until(() => audio('session.filter.ccReady'), 'No caption renderer');
    }
    await audio(`
        window.inputEnergy = 0;
        window.outputEnergy = 0;
        for (const [signal,key] of [[session.source,'inputEnergy'],[session.volume,'outputEnergy']]) {
            const tap = session.output.createScriptProcessor(2048, 1, 1);
            tap.onaudioprocess = event => {
                let energy = 0;
                for (const value of event.inputBuffer.getChannelData(0)) energy += value * value;
                window[key] += energy;
            };
            signal.connect(tap);
            tap.connect(session.output.destination);
        }
        true
    `);
    await closePopup();
    const gains = [await reading(clipA)];
    async function checkLine(index, words) {
        try {
            await until(async () => await overlay.isVisible() && await audio('lines.length') > index,
                'Missing muted voice caption', 7000);
        } catch (error) {
            console.log('Caption status', await audio('[state(),lines,session.filter?.ccReady,session.filter?.epoch]'),
                'visible elements', await overlay.count());
            throw error;
        }
        const line = await audio('lines[' + index + ']');
        console.log('Muted reader', line);
        assert.ok(line.split(/\s+/).length <= 24);
        assert.match(line, words);
        assert.equal(await overlay.textContent(), '', 'Transcript leaked into ordinary page text');
    }
    if (cc) await checkLine(0, /arrange|satisfactor|Kerry|Carrie/i);
    await sleep(1100);
    // Moving within the feed can replace the player and push a new URL.
    await page.evaluate(async () => {
        history.pushState({}, '', '/shorts/local-two');
        const old = document.querySelector('video');
        const next = document.createElement('video');
        next.srcObject = old.srcObject;
        old.replaceWith(next);
        await next.play();
    });
    const other = await reading('intro-1');
    if (delayed) {
        assert.ok(await picture.isVisible(), 'Lost delayed picture on replacement player');
        assert.equal(await audio('state().lookaheadMs'), 1000);
    }
    if (cc) {
        assert.equal(await overlay.count(), 0, 'Old line survived a swipe');
        assert.equal(await audio('lines.length'), 1, 'Captioned a different reader');
    }
    assert.ok(await isSelected(), 'Muted ID lost after a swipe or another speaker');
    await openPopup();
    assert.equal(await popup(`document.querySelector('${target}').textContent`), 'Unmute');
    if (cc) assert.ok(await popup('document.querySelector("#strict").checked && document.querySelector("#voice-cc").checked'));
    await click('#mute-btn');
    await until(() => audio('state().muted && state().muteId === 1'), 'Mute all cleared the choice');
    await click('#mute-btn');
    await until(() => audio('!state().muted && state().muteId === 1'), 'Unmute all cleared the choice');
    await closePopup();
    gains.push(await reading(clipB));
    if (cc) await checkLine(1, /drizzle|pedestrian|collar|trouser/i);
    await page.evaluate(() => history.replaceState({}, '', '/shorts/local-three'));
    gains.push(await reading(clipA));
    if (cc) await checkLine(2, /arrange|satisfactor|Kerry|Carrie/i);
    await openPopup();
    assert.ok(await isSelected(), 'Selection expired on the third return');
    if (cc) {
        await click('#voice-cc');
        await until(async () => !await overlay.count() && await audio('!state().voiceCC'), 'CC did not clear');
        await click('#strict');
        await until(() => audio('!state().strict && state().muteId === 1'), 'Strict mode cleared the selection');
    }
    await click(target);
    await until(() => audio('!state().muteId && !session.filter && session.dry.gain.value > 0.99'), 'Unmute failed');
    if (delayed) await until(async () => !await picture.count(), 'Unmute left a delayed picture');
    const unmuted = await reading(clipA);
    console.log('Output changes in dB', { gains, other, unmuted });
    assert.ok(gains.every(db => db < (cc ? -35 : -15)), 'Selected speaker came back at high volume');
    assert.ok(other > -1, 'Other reader got too quiet');
    assert.ok(Math.abs(unmuted) < 0.6, 'Unmute failed to restore the voice');
    await page.evaluate(() => {
        const tone = sound.createOscillator();
        tone.connect(sound.destination);
        tone.start();
    });
    console.log('PASS: same mute across pauses, player replacement, swipes, global mute and three returns');
};
