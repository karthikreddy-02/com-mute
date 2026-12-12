// Compare unit-length voice vectors. These thresholds are empirical, not
// probabilities. The gap rejects close calls between two known voices.
const MATCH = 0.61;
const MARGIN = 0.10;
const NEW_VOICE = 0.51;
const MAX_VOICES = 8;

function unit(vector) {
    const norm = Math.hypot(...vector);
    if (!Number.isFinite(norm) || norm < 1e-8) return null;
    return vector.map(value => value / norm);
}

function similarity(a, b) {
    return a.reduce((sum, value, i) => sum + value * b[i], 0);
}

function merge(a, b, weight) {
    return unit(a.map((value, i) => value * (1 - weight) + b[i] * weight));
}

class SpeakerTracker {
    profiles = [];
    candidate = null;

    match(vector, preview = false) {
        const sample = unit(vector);
        const previous = this.candidate;
        this.candidate = null;
        if (!sample) return null;
        const scores = this.profiles.map((profile, index) => ({
            index, score: similarity(profile, sample)
        })).sort((a, b) => b.score - a.score);
        const best = scores[0];
        // A short first window may recognize a familiar voice. Do not use
        // short windows to create or update profiles.
        if (preview) {
            if (best?.score >= 0.66 && (!scores[1] || best.score - scores[1].score >= 0.14)) {
                return best.index + 1;
            }
            return null;
        }
        if (best?.score >= MATCH) {
            if (scores.length > 1 && best.score - scores[1].score < MARGIN) return null;
            if (best.score >= 0.65) {
                this.profiles[best.index] = merge(this.profiles[best.index], sample, 0.2);
            }
            return best.index + 1;
        }
        if (best?.score > NEW_VOICE || this.profiles.length >= MAX_VOICES) return null;

        // Require two consistent windows before adding a voice. Never recycle
        // an ID, because the listener may have muted that ID earlier.
        if (previous && similarity(previous, sample) >= MATCH) {
            this.profiles.push(merge(previous, sample, 0.5));
            return this.profiles.length;
        }
        this.candidate = sample;
        return null;
    }
}

if (typeof module !== 'undefined') module.exports = { SpeakerTracker };
