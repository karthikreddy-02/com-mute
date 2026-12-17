const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const source = name => readFileSync(join(__dirname, '../extension/', name + '.js'), 'utf8');

test('Keep capture only across Shorts on the same origin, never across other sites', async () => {
    let update, stopped = 0, changed = 0;
    const runtime = {
        getURL: name => name,
        onConnect: { addListener() {} },
        onMessage: { addListener() {} }
    };
    const tabs = { onUpdated: { addListener(fn) { update = fn; } }, onRemoved: { addListener() {} } };
    const env = vm.createContext({ chrome: { runtime, tabs }, URL });
    vm.runInContext(source('background'), env);
    const current = { tabId: 12, shortsOrigin: env.shortsOrigin('https://www.youtube.com/shorts/first') };
    env.status = async () => current;
    env.stop = async () => stopped++;
    env.audio = async type => { assert.equal(type, 'short-changed'); changed++; };
    async function navigate(tabId, url) {
        update(tabId, { url, status: 'loading' }, { url });
        await vm.runInContext('pending', env);
    }
    await navigate(12, 'https://www.youtube.com/shorts/second?feature=share');
    await navigate(13, 'https://example.org/');
    assert.equal(stopped, 0);
    assert.equal(changed, 1);
    await navigate(12, 'https://www.youtube.com/watch?v=next');
    await navigate(12, 'https://www.youtube.com.example.org/shorts/elsewhere');
    await navigate(12, 'https://m.youtube.com/shorts/other');
    await navigate(12, undefined);
    assert.equal(stopped, 4);
    current.shortsOrigin = null;
    await navigate(12, 'https://www.youtube.com/shorts/unrelated');
    assert.equal(stopped, 5);
});

test('Never silently replace a selection or reapply it after explicit Unmute', async () => {
    const timers = new Set();
    const runtime = {
        sendMessage: async () => {},
        onMessage: {addListener() {}},
        connect() { throw new Error('Helper missing'); }
    };
    const env = vm.createContext({
        chrome: { runtime }, clearTimeout: fn => timers.delete(fn),
        setTimeout(fn) { timers.add(fn); return fn; }
    });
    vm.runInContext(source('filter') + '\n' + source('offscreen'), env);
    vm.runInContext(`session = {
        voices: [1, 2], muted: false, worker: {}, muteId: null, current: 1,
        output: {currentTime: 0}, volume: {gain: {
            cancelScheduledValues() {}, setTargetAtTime() {}
        }}
    }`, env);
    const voice = (id, muted) => env.command({ type: 'mute-voice', data: { id, muted } });
    const initial = await voice(1, true);
    assert.ok(initial.voices[0].muted && initial.filterError);
    assert.equal(timers.size, 1);
    const retry = [...timers][0];
    await assert.rejects(voice(2, true), /Unmute Voice 1/);
    for (const data of [true, false]) {
        const s = await env.command({type: 'toggle-mute', data});
        assert.equal(s.muteId, 1);
        assert.equal(s.muted, data);
        assert.ok(s.filterError);
    }
    assert.equal((await voice(1, false)).muteId, null);
    assert.equal(timers.size, 0);
    retry();
    assert.equal(env.state().filterId, null);
    assert.equal(env.state().filterError, null);
});
