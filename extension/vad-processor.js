// vad-processor.js
// AudioWorklet that slices the incoming 16kHz mono stream into fixed
// 512-sample frames (32ms at 16kHz) — the window size Silero VAD expects —
// and posts each completed frame to the offscreen document for inference.

class VadFrameProcessor extends AudioWorkletProcessor {
    constructor() {
        super();
        this.frame = new Float32Array(512);
        this.fill = 0;
    }

    process(inputs) {
        const channel = inputs[0] && inputs[0][0];
        if (!channel) {
            return true; // keep processor alive even during gaps
        }

        for (let i = 0; i < channel.length; i++) {
            this.frame[this.fill++] = channel[i];
            if (this.fill === this.frame.length) {
                // Post a copy; the local buffer keeps filling.
                this.port.postMessage(this.frame.slice(0));
                this.fill = 0;
            }
        }
        return true;
    }
}

registerProcessor('vad-frame-processor', VadFrameProcessor);
