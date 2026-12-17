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
            for (let i = 0; i < CHUNK; i++) {
                this.target[(start + i) & (RING - 1)] = data.samples[i];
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
            const remove = this.target[read] * 0.94;
            this.target[read] = 0;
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
