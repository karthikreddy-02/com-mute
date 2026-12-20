const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');

function extensionFile(name) {
    return readFileSync(join(__dirname, '../extension', name), 'utf8');
}

function processor(lag, delay) {
    let Filter;
    const messages = [];
    vm.runInNewContext(extensionFile('filter-processor.js'), {
        AudioWorkletProcessor: class {
            port = { postMessage: m => messages.push(structuredClone(m)), close() {} };
        },
        registerProcessor(name, implementation) {
            assert.equal(name, 'voice-filter');
            Filter = implementation;
        }
    });
    const node = new Filter({ processorOptions: { lag, delay } });
    const send = data => node.port.onmessage({ data });
    function tick(left, right) {
        const input = [new Float32Array(128).fill(left), new Float32Array(128).fill(right)];
        const output = [new Float32Array(128), new Float32Array(128)];
        const live = node.process([input], [output]);
        return { output, live };
    }
    return { node, messages, send, tick };
}

function verifyStereo(lag, delay) {
    const { messages, send, tick } = processor(lag, delay);
    const impulse = 66103;
    for (let i = 0; i < impulse + delay + 1024; i += 128) {
        const { output } = tick(0.75, 0.25);
        for (let j = 0; j < 128; j++) {
            const pos = i + j - delay;
            const removed = pos === impulse ? 0.47 : 0;
            assert.ok(Math.abs(output[0][j] - (pos < 0 ? 0 : 0.75 - removed)) < 1e-6);
            assert.ok(Math.abs(output[1][j] - (pos < 0 ? 0 : 0.25 - removed)) < 1e-6);
        }
        if (messages.length) {
            const { seq, samples } = messages.shift();
            assert.equal(samples.length, 1920);
            assert.ok(samples.every(value => value === 0.5));
            const prediction = new Float32Array(1920);
            if (seq === Math.floor((impulse + lag) / 1920)) prediction[(impulse + lag) % 1920] = 0.5;
            send({ seq, samples: prediction });
        }
    }
}

test('Align stereo samples after ring wrap in regular mode', () => verifyStereo(1212, 6144));
test('Align stereo samples after ring wrap in lookahead mode', () => verifyStereo(31932, 36864));
test('Align stereo samples after ring wrap with a one-second delay', () => verifyStereo(41532, 48000));

test('Align the full-block converter delay in every playback mode', () => {
    verifyStereo(1920, 6144);
    verifyStereo(32640, 36864);
    verifyStereo(42240, 48000);
});

test('Strict mute zeros both channels only near detected speech and releases after gaps', () => {
    const { messages, send, tick } = processor(0);
    send({ strict: true });
    for (let i = 0; i < 320; i++) {
        const { output } = tick(0.5, -0.25);
        if (messages.length) {
            const { seq } = messages.shift();
            const detected = seq === 3 || seq === 7;
            send({ seq, samples: new Float32Array(1920).fill(detected ? 0.1 : 0), detected });
        }
        // 48 ticks of audio delay, 15 ticks per 40 ms estimate.
        if (i >= 80 && i < 258) {
            assert.ok(output.every(channel => channel.every(x => x === 0)));
        } else if ((i >= 48 && i < 78) || i > 261) {
            assert.ok(output[0].every(x => x === 0.5));
            assert.ok(output[1].every(x => x === -0.25));
        }
    }
});

test('A late caption cannot replace the current Short or reactivate disabled CC', () => {
    const bridge = {};
    vm.runInNewContext(extensionFile('filter.js'), bridge);
    const texts = [];
    const f = { id: 3, epoch: 3, ccReady: true, captions: {
        postMessage: ({ text }) => texts.push(text), disconnect() {}
    } };
    bridge.showCaption(f, { cc: 2, caption: 'Earlier speaker' });
    bridge.showCaption(f, { cc: 3, caption: 'Three points' });
    bridge.closeCaptions(f);
    bridge.showCaption(f, { cc: 3, caption: 'Late line' });
    assert.deepEqual(texts, ['Voice 3 · Three points']);
});

test('A faint estimate under a loud sound cannot silence both channels', () => {
    const { messages, send, tick } = processor(0);
    send({ strict: true });
    for (let i = 0; i < 120; i++) {
        const { output } = tick(0.5, 0.5);
        if (messages.length) {
            const { seq } = messages.shift();
            send({ seq, samples: new Float32Array(1920).fill(0.05), detected: true });
        }
        if (i >= 48) assert.ok(output.every(channel => channel.every(x => x > 0.45)));
    }
});

test('Release strict mute after 80 ms of predicted absence at a speaker change', () => {
    const { messages, send, tick } = processor(0);
    send({ strict: true });
    for (let i = 0; i < 142; i++) {
        const { output } = tick(0.5, -0.25);
        if (messages.length) {
            const { seq } = messages.shift();
            const detected = seq === 2;
            send({ seq, samples: new Float32Array(1920).fill(detected ? 0.1 : 0), detected,
                shortRelease: detected });
        }
        // The voice ends at tick 93. Two 40 ms blocks add 30 ticks.
        if (i >= 93 && i < 123) assert.ok(output.every(channel => channel.every(x => x === 0)));
        if (i >= 125) assert.ok(output[0].every(x => x === 0.5));
    }
});

test('Remove residual solo speech, keep stereo detail and release for mixed speech', () => {
    const { messages, send, tick } = processor(0);
    for (let i = 0; i < 90; i++) {
        const { output } = tick(0.35, 0.15);
        if (messages.length) {
            const { seq } = messages.shift();
            // The first estimate leaves 6% of the center amplitude.
            // The next estimate accounts for less than half of that signal.
            send({ seq, samples: new Float32Array(1920).fill(seq === 0 ? 0.25 : 0.1) });
        }
        if (i < 50 || (i >= 63 && i < 65)) continue;
        const center = i < 63 ? 0 : 0.25 - 0.94 * 0.1;
        assert.ok(output[0].every(x => Math.abs(x - (center + 0.1)) < 1e-6));
        assert.ok(output[1].every(x => Math.abs(x - (center - 0.1)) < 1e-6));
    }
});

test('Discard a late estimate, pass the original through and end the worklet on Stop', () => {
    const { messages, send, tick } = processor(1212);
    for (let i = 0; i < 55; i++) tick(0.5, 0.125);
    send({ seq: 0, samples: new Float32Array(1920).fill(1) });
    assert.ok(messages.at(-1).late);
    for (let i = 0; i < 165; i++) {
        const { output } = tick(0.5, 0.125);
        assert.ok(output[0].every(x => x === 0.5));
        assert.ok(output[1].every(x => x === 0.125));
    }
    send({ stop: true });
    assert.equal(tick(0, 0).live, false);
});

test('Recover from brief bursts of late blocks but stop on sustained overload', () => {
    const bridge = {};
    vm.runInNewContext(extensionFile('filter.js'), bridge);
    const f = { late: 0, recentMisses: [] };
    for (const start of [0, 50, 300, 500]) {
        for (let n = start; n < start + 6; n++) assert.equal(bridge.overloaded(f, n), false);
    }
    assert.equal(f.late, 24);
    assert.equal(f.recentMisses.length, 6);
    for (let n = 506; n < 514; n++) assert.equal(bridge.overloaded(f, n), false);
    assert.equal(bridge.overloaded(f, 514), true);
});

test('Keep unique samples from overlapping reference windows and discard them on reset', async () => {
    const messages = [];
    const worker = {
        importScripts() {}, SpeakerTracker: require('../extension/speaker-tracker.js').SpeakerTracker, postMessage: m => messages.push(m),
        self: { location: { href: 'https://commute.test/' } }, URL,
        ort: { Tensor: class {}, env: { wasm: {} }, InferenceSession: { create: async () => ({}) } }
    };
    vm.runInNewContext(extensionFile('recognition.js'), worker);
    const original = Float32Array.from({ length: 64000 }, (_, i) => i);
    // The third window waited five extra frames for speech after a pause.
    for (const i of [0, 8192, 18944, 27136]) {
        worker.saveReference(3, original.slice(i, i + 22528), i === 18944 ? 10752 : 8192);
    }
    await worker.processFrame({ type: 'reference', id: 3 });
    const reference = messages.find(m => m.id === 3).reference;
    assert.equal(reference.length, 48000);
    assert.ok(reference.every((value, i) => value === i));
    await worker.processFrame({ type: 'reset' });
    await worker.processFrame({ type: 'reference', id: 3 });
    assert.equal(messages.at(-1).reference, null);
});

test('Release a muted speaker promptly but keep short pauses in a reference', async () => {
    const worker = {
        importScripts() {}, SpeakerTracker: require('../extension/speaker-tracker.js').SpeakerTracker, postMessage() {},
        self: { location: { href: 'https://commute.test/' } }, URL,
        ort: { Tensor: class {}, env: { wasm: {} }, InferenceSession: { create: async () => ({}) } }
    };
    vm.createContext(worker);
    const run = code => vm.runInContext(code, worker);
    run(extensionFile('recognition.js'));
    await run('queue');
    worker.speechProbability = async frame => frame[0];
    await worker.processFrame({ frame: [1] });
    run('current = 3');
    for (let i = 0; i < 5; i++) await worker.processFrame({ frame: [0] });
    assert.equal(run('current'), null);
    assert.equal(run('speaking'), false);
    assert.equal(run('frames.length'), 6);
    await worker.processFrame({ frame: [1] });
    assert.equal(run('frames.length'), 7);
    for (let i = 0; i < 12; i++) await worker.processFrame({ frame: [0] });
    assert.equal(run('frames.length'), 0);
});
