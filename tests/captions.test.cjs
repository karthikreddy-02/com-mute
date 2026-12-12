const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { runInNewContext } = require('node:vm');
const path = require('node:path');

function toggle(videos, hostname = 'example.org') {
    const code = readFileSync(path.resolve(__dirname, '../extension/captions.js'), 'utf8');
    return runInNewContext(code + '\ntogglePlayerCaptions()', {
        location: { hostname }, navigator: { language: 'en-US' },
        document: { querySelectorAll: () => videos }
    });
}

test('captions target the playing video and leave metadata alone', () => {
    const paused = { paused: true, textTracks: [{ kind: 'subtitles', mode: 'disabled' }] };
    const video = { paused: false, textTracks: [
        { kind: 'metadata', mode: 'hidden' },
        { kind: 'subtitles', language: 'es', mode: 'disabled' },
        { kind: 'captions', language: 'en', mode: 'disabled' }
    ] };
    assert.equal(toggle([paused, video]), 'Player captions on.');
    assert.equal(paused.textTracks[0].mode, 'disabled');
    assert.deepEqual(video.textTracks.map(t => t.mode), ['hidden', 'disabled', 'showing']);
    assert.equal(toggle([video]), 'Player captions off.');
    assert.equal(video.textTracks[2].mode, 'disabled');
});

test('an unavailable YouTube control never reports successful captions', () => {
    const button = {
        getAttribute: key => key === 'aria-label' ? 'Subtitles/closed captions unavailable' : 'true',
        click: () => assert.fail('Clicked an unavailable button')
    };
    const video = { closest: () => ({ querySelector: () => button }) };
    assert.match(toggle([video], 'www.youtube.com'), /no captions/);
});

test('missing video or missing caption tracks return a useful message', () => {
    assert.match(toggle([]), /No video/);
    assert.match(toggle([{ textTracks: [] }]), /No compatible captions/);
});
