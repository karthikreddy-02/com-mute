// Run only on a click, in the active tab. Do not read captions or video content.
function togglePlayerCaptions() {
    const video = [...document.querySelectorAll('video')].sort((a, b) =>
        Number(a.paused) - Number(b.paused) ||
        (b.clientWidth * b.clientHeight) - (a.clientWidth * a.clientHeight)
    )[0];
    if (!video) return 'No video found on this page.';

    if (/(^|\.)youtube(-nocookie)?\.com$/.test(location.hostname)) {
        const button = video.closest('.html5-video-player')?.querySelector('.ytp-subtitles-button');
        if (button && /unavailable/i.test(button.getAttribute('aria-label') || '')) {
            return 'YouTube has no captions for this video.';
        }
        if (button && !button.disabled && button.getAttribute('aria-disabled') !== 'true'
            && button.getClientRects().length) {
            button.click();
            const pressed = button.getAttribute('aria-pressed');
            if (pressed === 'true') return 'YouTube captions on.';
            if (pressed === 'false') return 'YouTube captions off.';
            return 'Caption control sent to YouTube.';
        }
    }

    const tracks = [...video.textTracks].filter(track =>
        track.kind === 'captions' || track.kind === 'subtitles'
    );
    if (!tracks.length) return 'No compatible captions found. Check the player menu.';
    const visible = tracks.filter(track => track.mode === 'showing');
    if (visible.length) {
        visible.forEach(track => { track.mode = 'disabled'; });
        return 'Player captions off.';
    }
    const preferred = tracks.find(track => track.language &&
        track.language.split('-')[0] === navigator.language.split('-')[0]);
    (preferred || tracks[0]).mode = 'showing';
    return 'Player captions on.';
}
