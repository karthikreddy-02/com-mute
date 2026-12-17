// Only install this listener when the user requests muted-voice captions.
(() => {
    if (globalThis.comMuteCaptionsInstalled) return;
    globalThis.comMuteCaptionsInstalled = true;
    chrome.runtime.onConnect.addListener(port => {
        if (port.name !== 'voice-subtitles') return;
        const box = document.createElement('div');
        box.dataset.comMuteCc = '';
        box.style.cssText = 'all:initial;position:fixed;display:block;pointer-events:none;' +
            'z-index:2147483647;text-align:center;transform:translate(-50%,-100%)';
        const line = document.createElement('span');
        line.style.cssText = 'color:white;background:#080e10ed;padding:3px 7px;border-radius:4px;' +
            'box-decoration-break:clone;-webkit-box-decoration-break:clone;overflow-wrap:anywhere';
        // Keep the text out of the page's ordinary DOM. Always use plain text.
        box.attachShadow({ mode: 'closed' }).append(line);
        let timer, follow;
        function hide() {
            clearTimeout(timer);
            clearInterval(follow);
            box.remove();
            line.textContent = '';
        }
        function position() {
            const videos = [...document.querySelectorAll('video')]
                .filter(v => !v.ended && v.clientWidth && v.clientHeight)
                .map(v => ({ paused: v.paused, rect: v.getBoundingClientRect() }))
                .filter(({ rect: r }) => r.bottom > 0 && r.right > 0 && r.top < innerHeight && r.left < innerWidth)
                .sort((a, b) => Number(a.paused) - Number(b.paused) ||
                    b.rect.width * b.rect.height - a.rect.width * a.rect.height);
            const r = videos[0]?.rect || { left: 0, width: innerWidth, bottom: innerHeight, height: innerHeight };
            const host = document.fullscreenElement || document.documentElement;
            if (box.parentNode !== host) host.append(box);
            box.style.left = (r.left + r.width / 2) + 'px';
            box.style.top = (Math.min(innerHeight, r.bottom) - r.height * 0.14) + 'px';
            box.style.width = Math.min(920, r.width * 0.90) + 'px';
            box.style.font = '600 ' + Math.max(14, Math.min(28, r.width / 37)) + 'px/1.5 system-ui,sans-serif';
        }
        port.onMessage.addListener(({ text }) => {
            hide();
            if (!text) return;
            line.textContent = text;
            position();
            follow = setInterval(position, 250);
            timer = setTimeout(hide, 4500);
        });
        port.onDisconnect.addListener(hide);
        port.postMessage({ ready: true });
    });
})();
