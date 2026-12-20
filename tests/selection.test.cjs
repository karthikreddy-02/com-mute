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
    assert.equal(env.state().wide, false);
    const wider = await env.command({ type: 'set-wide', data: true });
    assert.equal(wider.wide, true);
    assert.equal(wider.filterId, null);
    const delay = data => env.command({ type: 'set-lookahead', data });
    await assert.rejects(delay(1234), /Unsupported playback delay/);
    for (const ms of [768, 1000, 0]) assert.equal((await delay(ms)).lookaheadMs, ms);
    const initial = await voice(1, true);
    assert.ok(initial.voices[0].muted && initial.filterError);
    const standard = await env.command({ type: 'set-wide', data: false });
    assert.equal(standard.wide, false);
    assert.equal(standard.muteId, 1);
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

test('Ignore obsolete picture connections after a swipe and cancel pending video changes on Stop', () => {
    const timers = new Set();
    const env = vm.createContext({
        clearTimeout: timer => timers.delete(timer),
        setTimeout(fn) { timers.add(fn); return fn; }
    });
    vm.runInContext(source('filter'), env);
    let disconnected = 0;
    const f = { lookaheadMs: 1000, active: true, pictureReady: true,
        picture: { disconnect() { disconnected++; } }, epoch: 0 };
    const s = { filter: f, muteId: 3 };
    env.refreshPicture(s, f);
    env.refreshPicture(s, f);
    assert.equal(disconnected, 1);
    assert.equal(timers.size, 1);
    assert.equal(s.muteId, 3);
    assert.equal(f.pictureReady, false);
    const queued = [...timers][0];
    env.stopFilter(s);
    assert.equal(timers.size, 0);
    queued();
    assert.equal(s.filter, null);
});
