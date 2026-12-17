// Injected in the isolated world of the chosen tab only when Lookahead starts.
// Leave the player running and keep only a short queue of local frames.
(() => {
    if (globalThis.comMuteVideoInstalled) return;
    globalThis.comMuteVideoInstalled = true;
    let release;
    chrome.runtime.onConnect.addListener(port => {
        if (port.name !== 'delay-player') return;
        release?.();
        let video, overlay, draw, buffer, captureId, renderId, active, ready, stopped;
        const frames = [];
        const events = new AbortController();
        let last = -Infinity;
        const discard = () => {
            for (const frame of frames) frame.image.close();
            frames.length = 0;
            overlay?.remove();
        };
        function stop() {
            if (stopped) return;
            stopped = true;
            events.abort();
            if (captureId !== undefined) video.cancelVideoFrameCallback(captureId);
            cancelAnimationFrame(renderId);
            discard();
            port.disconnect();
            if (release === stop) release = null;
        }
        release = stop;
        port.onDisconnect.addListener(stop);
        const listen = (target, event, handler) =>
            target.addEventListener(event, handler, { signal: events.signal });

        function attach() {
            if (overlay.isConnected) return;
            video.after(overlay);
            if (overlay.offsetParent !== video.offsetParent) throw new Error('Incompatible video layout');
        }
        function position() {
            const style = getComputedStyle(video);
            Object.assign(overlay.style, {
                top: video.offsetTop + 'px', left: video.offsetLeft + 'px',
                width: video.offsetWidth + 'px', height: video.offsetHeight + 'px',
                objectFit: style.objectFit, objectPosition: style.objectPosition,
                transform: style.transform, transformOrigin: style.transformOrigin,
                zIndex: style.zIndex
            });
        }
        function present(now) {
            if (stopped) return;
            try {
                if (!video.isConnected || video.mediaKeys || document.fullscreenElement === video ||
                    document.pictureInPictureElement === video) return stop();
                if (frames.length && frames[0].time <= now) {
                    while (frames.length > 1 && frames[1].time <= now) frames.shift().image.close();
                    const frame = frames.shift();
                    try {
                        if (overlay.width !== frame.image.width || overlay.height !== frame.image.height) {
                            overlay.width = frame.image.width;
                            overlay.height = frame.image.height;
                        }
                        draw.drawImage(frame.image, 0, 0);
                    } finally {
                        frame.image.close();
                    }
                    if (!ready) {
                        ready = true;
                        port.postMessage({ ready: true });
                    }
                    if (active) {
                        attach();
                        position();
                    }
                }
                renderId = requestAnimationFrame(present);
            } catch {
                stop();
            }
        }
        // The delayed picture covers the browser's native subtitle layer.
        // Draw only currently showing WebVTT cues, on their matching frame.
        function subtitles(width, height) {
            const lines = [];
            for (const track of video.textTracks) {
                if (track.mode !== 'showing' || !['captions', 'subtitles'].includes(track.kind)) continue;
                for (const cue of track.activeCues || []) {
                    if (cue.getCueAsHTML) lines.push(...cue.getCueAsHTML().textContent.split('\n'));
                }
            }
            if (!lines.length) return;
            const size = Math.max(12, Math.round(height * 0.05));
            buffer.font = '600 ' + size + 'px sans-serif';
            buffer.textAlign = 'center';
            buffer.lineWidth = Math.max(2, size * 0.15);
            buffer.strokeStyle = 'black';
            buffer.fillStyle = 'white';
            const visible = lines.slice(-4);
            visible.forEach((line, i) => {
                const y = height * 0.93 - (visible.length - i - 1) * size * 1.2;
                buffer.strokeText(line, width / 2, y, width * 0.92);
                buffer.fillText(line, width / 2, y, width * 0.92);
            });
        }
        function begin(delayMs, shorts) {
            const area = v => {
                if (!shorts) return v.clientWidth * v.clientHeight;
                const r = v.getBoundingClientRect();
                return Math.max(0, Math.min(innerWidth, r.right) - Math.max(0, r.left)) *
                    Math.max(0, Math.min(innerHeight, r.bottom) - Math.max(0, r.top));
            };
            video = [...document.querySelectorAll('video')]
                .filter(v => !v.paused && !v.ended && v.readyState >= 2 && area(v) &&
                    getComputedStyle(v).visibility !== 'hidden')
                .sort((a, b) => area(b) - area(a))[0];
            if (!video?.requestVideoFrameCallback || video.mediaKeys || ![768, 1000].includes(delayMs)) return stop();
            const capacity = Math.ceil(delayMs / 32) + 2;
            overlay = document.createElement('canvas');
            overlay.dataset.comMuteDelay = String(delayMs);
            overlay.setAttribute('aria-hidden', 'true');
            overlay.style.cssText = 'position:absolute;pointer-events:none;background:black;display:block;margin:0;border:0;padding:0';
            draw = overlay.getContext('2d', { alpha: false });
            if (!draw) return stop();
            const surface = new OffscreenCanvas(1, 1);
            buffer = surface.getContext('2d', { alpha: false });
            if (!buffer) return stop();

            function capture(now, metadata) {
                if (stopped) return;
                try {
                    const time = metadata.expectedDisplayTime;
                    // Limit memory and GPU work even for a 4K high-frame-rate source.
                    if (!document.hidden && time - last >= 32 && !video.seeking) {
                        const scale = Math.min(1, 1280 / video.videoWidth, 720 / video.videoHeight);
                        const width = Math.max(1, Math.round(video.videoWidth * scale));
                        const height = Math.max(1, Math.round(video.videoHeight * scale));
                        if (surface.width !== width || surface.height !== height) {
                            surface.width = width;
                            surface.height = height;
                        }
                        buffer.drawImage(video, 0, 0, width, height);
                        subtitles(width, height);
                        if (frames.length >= capacity) frames.shift().image.close();
                        frames.push({ image: surface.transferToImageBitmap(), time: time + delayMs });
                        last = time;
                    }
                    captureId = video.requestVideoFrameCallback(capture);
                } catch {
                    stop();
                }
            }
            listen(window, 'pagehide', stop);
            listen(video, 'encrypted', stop);
            listen(video, 'emptied', stop);
            listen(video, 'enterpictureinpicture', stop);
            listen(video, 'seeking', discard);
            listen(document, 'visibilitychange', () => { if (document.hidden) discard(); });
            captureId = video.requestVideoFrameCallback(capture);
            renderId = requestAnimationFrame(present);
        }
        port.onMessage.addListener(message => {
            try {
                if (message.show && ready) active = true;
                else if (!video) begin(message.delayMs, message.shorts);
                else stop();
            } catch {
                stop();
            }
        });
    });
})();
