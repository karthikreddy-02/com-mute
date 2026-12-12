document.addEventListener('DOMContentLoaded', () => {
    const startBtn = document.getElementById('start-btn');
    const stopBtn = document.getElementById('stop-btn');
    const muteBtn = document.getElementById('mute-btn');
    const statusDiv = document.getElementById('status');
    const vadDot = document.getElementById('vad-dot');
    const vadLabel = document.getElementById('vad-label');

    let muted = false;

    function setVad(speaking) {
        vadDot.classList.toggle('speaking', speaking);
        vadLabel.textContent = speaking ? 'Speaking' : 'Silent';
    }

    function resetVad() {
        vadDot.classList.remove('speaking');
        vadLabel.textContent = '—';
    }

    function setRunningUI(running) {
        startBtn.disabled = running;
        stopBtn.disabled = !running;
        muteBtn.disabled = !running;
        if (!running) {
            muted = false;
            updateMuteButton();
            resetVad();
        } else {
            setVad(false);
        }
    }

    function updateMuteButton() {
        muteBtn.textContent = `Mute (all) — ${muted ? 'ON' : 'OFF'}`;
        muteBtn.classList.toggle('muted', muted);
    }

    startBtn.addEventListener('click', () => {
        chrome.runtime.sendMessage({ type: 'start-capture' }, (response) => {
            if (response && response.status === 'started') {
                statusDiv.innerText = 'Listening (audio delayed ~1.5s)...';
                setRunningUI(true);
            } else {
                statusDiv.innerText = 'Failed to start.';
            }
        });
    });

    stopBtn.addEventListener('click', () => {
        chrome.runtime.sendMessage({ type: 'stop-capture' }, (response) => {
            if (response && response.status === 'stopped') {
                statusDiv.innerText = 'Stopped.';
                setRunningUI(false);
            }
        });
    });

    muteBtn.addEventListener('click', () => {
        muted = !muted;
        updateMuteButton();
        // Talk straight to the offscreen document (it filters on target).
        chrome.runtime.sendMessage({
            target: 'offscreen',
            type: 'toggle-mute',
            data: muted
        });
    });

    // Live speaking/silent updates from the VAD running in the offscreen doc.
    chrome.runtime.onMessage.addListener((message) => {
        if (message.type === 'vad-status') {
            setVad(Boolean(message.data && message.data.speaking));
        }
    });
});
