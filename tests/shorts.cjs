// The host page and all feed URLs are fulfilled locally by tests/brave.cjs.
// Test a single click, three returns, another reader, global mute, and unmute.
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');

module.exports = async function testShorts({ page, audio, popup, click, until, sleep, openPopup, closePopup }) {
    const target = '#voices li:first-child .voice-mute';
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
        await sleep(4550);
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
    await click(target);
    await until(isSelected, 'No active speaker mute', 12000);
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
    assert.ok(await isSelected(), 'Muted ID lost after a swipe or another speaker');
    await openPopup();
    assert.equal(await popup(`document.querySelector('${target}').textContent`), 'Unmute');
    await click('#mute-btn');
    await until(() => audio('state().muted && state().muteId === 1'), 'Mute all cleared the choice');
    await click('#mute-btn');
    await until(() => audio('!state().muted && state().muteId === 1'), 'Unmute all cleared the choice');
    await closePopup();
    gains.push(await reading(clipB));
    await page.evaluate(() => history.replaceState({}, '', '/shorts/local-three'));
    gains.push(await reading(clipA));
    await openPopup();
    assert.ok(await isSelected(), 'Selection expired on the third return');
    await click(target);
    await until(() => audio('!state().muteId && !session.filter && session.dry.gain.value > 0.99'), 'Unmute failed');
    const unmuted = await reading(clipA);
    console.log('Output changes in dB', { gains, other, unmuted });
    assert.ok(gains.every(db => db < -15), 'Selected speaker came back at high volume');
    assert.ok(other > -1, 'Other reader got too quiet');
    assert.ok(Math.abs(unmuted) < 0.6, 'Unmute failed to restore the voice');
    await page.evaluate(() => {
        const tone = sound.createOscillator();
        tone.connect(sound.destination);
        tone.start();
    });
    console.log('PASS: same mute across pauses, player replacement, swipes, global mute and three returns');
};
