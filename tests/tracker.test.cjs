const { test } = require('node:test');
const assert = require('node:assert/strict');
const { SpeakerTracker } = require('../extension/speaker-tracker.js');

function vector(index) {
    const sample = new Float32Array(10);
    sample[index] = 1;
    return sample;
}

test('four distinct voices keep their numbers in a different order', () => {
    const tracker = new SpeakerTracker();
    for (let i = 0; i < 4; i++) {
        assert.equal(tracker.match(vector(i)), null);
        assert.equal(tracker.match(vector(i)), i + 1);
    }
    for (const i of [2, 0, 3, 1]) {
        assert.equal(tracker.match(vector(i).map(v => 7 * v)), i + 1);
    }
});

test('reject silence, nonfinite data and a tie between known voices', () => {
    const tracker = new SpeakerTracker();
    for (const i of [0, 0, 1, 1]) tracker.match(vector(i));
    assert.equal(tracker.match(new Float32Array(10)), null);
    assert.equal(tracker.match(vector(0).fill(NaN)), null);
    const mixed = vector(0);
    mixed[1] = 1;
    assert.equal(tracker.match(mixed), null);
    assert.equal(tracker.match(mixed, true), null);
    assert.equal(tracker.profiles.length, 2);
});

test('previews can match a voice but cannot add one', () => {
    const tracker = new SpeakerTracker();
    tracker.match(vector(0));
    tracker.match(vector(0));
    assert.equal(tracker.match(vector(0), true), 1);
    assert.equal(tracker.match(vector(1), true), null);
    assert.equal(tracker.match(vector(1)), null);
    assert.equal(tracker.profiles.length, 1);
});

test('no ID recycling at capacity and no guesses for new voices', () => {
    const tracker = new SpeakerTracker();
    for (let i = 0; i < 8; i++) {
        tracker.match(vector(i));
        tracker.match(vector(i));
    }
    assert.equal(tracker.match(vector(9)), null);
    assert.equal(tracker.match(vector(9)), null);
    assert.equal(tracker.profiles.length, 8);
    assert.equal(tracker.match(vector(2)), 3);
});
