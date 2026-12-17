// Subtract only the centered voice estimate. Left and right keep their own
// original audio. The processing clock and all sample offsets are at 48 kHz.
const CHUNK = 1920;
const RING = 65536; // Cover the maximum playback delay and in-flight blocks.

class FilterProcessor extends AudioWorkletProcessor {
    constructor({ processorOptions }) {
        super();
        this.lag = processorOptions.lag;
        this.delay = processorOptions.delay ?? 6144;
        this.position = 0;
        this.channels = [new Float32Array(RING), new Float32Array(RING)];
        this.target = new Float32Array(RING);
        this.solo = new Uint8Array(RING);
        this.fade = 0;
        this.chunk = new Float32Array(CHUNK);
        this.port.onmessage = ({ data }) => {
            if (data.stop) {
                this.stopped = true;
                this.port.close();
                return;
            }
            const start = data.seq * CHUNK - this.lag;
            // Never play stale predictions against a different portion of audio.
            if (start < this.position - this.delay) {
                this.port.postMessage({ late: true, seq: data.seq });
                return;
            }
            // When the selected voice explains almost all the center signal,
            // remove the remaining center leakage. Keep the stereo difference.
            let power = 0, residual = 0;
            for (let i = 0; i < CHUNK; i++) {
                const index = (start + i) & (RING - 1);
                const center = (this.channels[0][index] + this.channels[1][index]) * 0.5;
                const leftover = center - 0.94 * data.samples[i];
                power += center * center;
                residual += leftover * leftover;
                this.target[index] = data.samples[i];
            }
            if (power > 1e-7 * CHUNK && residual < 0.015 * power) {
                for (let i = 0; i < CHUNK; i++) this.solo[(start + i) & (RING - 1)] = 1;
            }
        };
    }

    process(inputs, outputs) {
        if (this.stopped) return false;
        const input = inputs[0];
        const output = outputs[0];
        for (let i = 0; i < output[0].length; i++) {
            const pos = this.position++;
            const write = pos & (RING - 1);
            const read = (pos - this.delay) & (RING - 1);
            const left = input[0]?.[i] ?? 0;
            const right = input[1]?.[i] ?? left;
            this.channels[0][write] = left;
            this.channels[1][write] = right;
            const estimate = this.target[read] * 0.94;
            const center = (this.channels[0][read] + this.channels[1][read]) * 0.5;
            this.fade = Math.min(1, Math.max(0, this.fade + (this.solo[read] ? 1 : -1) / 192));
            const remove = estimate + (center - estimate) * this.fade;
            this.target[read] = 0;
            this.solo[read] = 0;
            for (let c = 0; c < 2; c++) {
                const sample = this.channels[c][read] - remove;
                output[c][i] = Math.max(-1, Math.min(1, sample));
            }
            const offset = pos % CHUNK;
            this.chunk[offset] = (left + right) * 0.5;
            if (offset === CHUNK - 1) {
                this.port.postMessage({ samples: this.chunk, seq: Math.floor(pos / CHUNK) });
            }
        }
        return true;
    }
}

registerProcessor('voice-filter', FilterProcessor);
