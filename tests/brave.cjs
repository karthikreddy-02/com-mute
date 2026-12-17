// Optional end-to-end check. No personal browser profile or external website.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

const extension = path.resolve(__dirname, '../extension');
const executablePath = process.env.BRAVE_PATH ||
    '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser';
const shorts = process.argv.includes('--shorts');
const url = shorts ? 'https://www.youtube.com/shorts/local-one' : 'https://commute.test/';
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

async function until(check, message, timeout = 5000) {
    const deadline = Date.now() + timeout;
    do {
        if (await check()) return;
        await sleep(50);
    } while (Date.now() < deadline);
    throw new Error(message);
}

// Playwright does not list toolbar popups and offscreen documents as tabs.
// Use the browser protocol to exercise the actual popup on the test video.
function evaluator(browser, origin) {
    return async (file, expression) => {
        const { targetInfos } = await browser.send('Target.getTargets');
        const target = targetInfos.find(t => t.url === origin + file);
        assert.ok(target, 'Missing ' + file);
        const { sessionId } = await browser.send('Target.attachToTarget', {
            targetId: target.targetId, flatten: false
        });
        let listener, timer;
        try {
            const response = new Promise((resolve, reject) => {
                timer = setTimeout(() => reject(new Error('Timed out on ' + file)), 8000);
                listener = event => {
                    if (event.sessionId !== sessionId) return;
                    const message = JSON.parse(event.message);
                    if (message.id !== 1) return;
                    if (message.error || message.result.exceptionDetails) reject(new Error(event.message));
                    else resolve(message.result.result.value);
                };
                browser.on('Target.receivedMessageFromTarget', listener);
            });
            await browser.send('Target.sendMessageToTarget', {
                sessionId, message: JSON.stringify({
                    id: 1, method: 'Runtime.evaluate',
                    params: { expression, awaitPromise: true, returnByValue: true }
                })
            });
            return await response;
        } finally {
            clearTimeout(timer);
            browser.off('Target.receivedMessageFromTarget', listener);
            await browser.send('Target.detachFromTarget', { sessionId }).catch(() => {});
        }
    };
}

async function run(context) {
    const worker = context.serviceWorkers().find(w => w.url().endsWith('/background.js')) ||
        await context.waitForEvent('serviceworker', w => w.url().endsWith('/background.js'));
    const page = context.pages()[0];
    await context.route(new URL(url).origin + '/**', route => route.fulfill({
        contentType: 'text/html', body: '<button>Play</button><video></video>'
    }));
    await page.goto(url);
    await page.evaluate(() => {
        const video = document.querySelector('video');
        const canvas = document.createElement('canvas');
        const paint = canvas.getContext('2d');
        window.flash = () => {
            paint.fillStyle = '#fff';
            paint.fillRect(0, 0, 300, 150);
            const tone = sound.createOscillator();
            const gain = sound.createGain();
            gain.gain.value = 0.25;
            tone.connect(gain).connect(sound.destination);
            tone.start();
            tone.stop(sound.currentTime + 0.13);
            setTimeout(() => paint.clearRect(0, 0, 300, 150), 200);
        };
        setInterval(() => paint.fillText(String(Date.now()), 10, 10), 50);
        const stream = canvas.captureStream(20);
        const sound = window.sound = new AudioContext();
        const dest = window.dest = sound.createMediaStreamDestination();
        stream.addTrack(dest.stream.getAudioTracks()[0]);
        video.srcObject = stream;
        video.addTextTrack('captions', 'English', 'en');
        document.querySelector('button').onclick = async () => {
            await sound.resume();
            const osc = window.osc = sound.createOscillator();
            const gain = sound.createGain();
            gain.gain.value = 0.025;
            osc.connect(gain).connect(dest);
            osc.start();
            await video.play();
        };
    });
    await page.click('button');
    const video = () => page.locator('video').evaluate(v => ({
        time: v.currentTime, paused: v.paused, muted: v.muted, captions: v.textTracks[0].mode
    }));
    await until(async () => (await video()).time > 0, 'No video playback');
    const browser = await context.browser().newBrowserCDPSession();
    const id = new URL(worker.url()).host;
    const origin = 'chrome-extension://' + id + '/';
    const evaluate = evaluator(browser, origin);
    const popup = expression => evaluate('popup.html', expression);
    const audio = expression => evaluate('offscreen.html', expression);
    const click = selector => popup('document.querySelector(' + JSON.stringify(selector) + ').click()');
    const targets = async () => (await browser.send('Target.getTargets')).targetInfos;
    const openPopup = async () => {
        const tabs = await browser.send('Target.getTargets', { filter: [{ type: 'tab' }] });
        const targetId = tabs.targetInfos.find(t => t.url === page.url()).targetId;
        await browser.send('Extensions.triggerAction', { id, targetId });
        await until(async () => (await targets()).some(t => t.url === origin + 'popup.html'),
            'No action popup');
        await until(() => popup('document.querySelector("#start-btn")?.disabled === false'),
            'Popup did not initialize');
    };
    const stopped = async () => !(await targets()).some(t => t.url === origin + 'offscreen.html');

    await openPopup();
    const before = await video();
    await click('#start-btn');
    await until(() => popup('!document.querySelector("#stop-btn").hidden'), 'Start failed');
    // Measure samples after the volume control, rather than the volume setting alone.
    await audio(`
        window.meter = session.output.createAnalyser();
        session.volume.connect(meter);
        window.peak = () => {
            const samples = new Float32Array(meter.fftSize);
            meter.getFloatTimeDomainData(samples);
            return Math.max(...samples.map(Math.abs));
        };
        true
    `);
    await until(() => audio('peak() > 0.01'), 'Silent output at Start', 1100);
    await until(() => audio('state().analysis === "ready"'), 'Models unavailable', 12000);
    await click('#captions');
    await until(async () => (await video()).captions === 'showing', 'Captions failed');
    await click('#captions');
    await until(async () => (await video()).captions === 'disabled', 'Captions stayed on');
    await click('#mute-btn');
    await until(() => audio('peak() < 0.0001'), 'Mute failed');
    await popup('window.close()').catch(() => {});
    await until(async () => !(await targets()).some(t => t.url === origin + 'popup.html'),
        'Popup did not close');
    await openPopup();
    assert.equal(await popup('document.querySelector("#mute-btn").textContent'), 'Unmute all');
    await click('#mute-btn');
    await until(() => audio('peak() > 0.01'), 'Unmute failed');
    const during = await video();
    assert.ok(during.time > before.time && !during.paused && !during.muted);
    console.log('PASS: continuous video, audio, captions and popup recovery');

    if (shorts || process.argv.includes('--filter')) {
        const closePopup = async () => {
            await popup('window.close()').catch(() => {});
            await until(async () => !(await targets()).some(t => t.url === origin + 'popup.html'),
                'Popup did not close');
        };
        const check = shorts ? require('./shorts.cjs') : require('./filter.cjs');
        await check({ page, audio, popup, click, until, sleep, openPopup, closePopup, video });
    } else if (process.argv.includes('--voices')) {
        await require('./voices.cjs')({ page, audio, click, until, sleep });
    }
    await audio('session.worker.dispatchEvent(new ErrorEvent("error"))');
    await until(() => audio('state().analysis === "failed" && peak() > 0.01'),
        'Playback failed after recognition error');
    await click('#stop-btn');
    await until(stopped, 'Capture survived Stop');
    await until(() => popup('!document.querySelector("#start-btn").disabled'), 'Stop failed');
    await page.evaluate(() => window.sound.suspend());
    await sleep(400);
    await click('#start-btn');
    await until(() => popup('!document.querySelector("#stop-btn").hidden'), 'Silent Start failed');
    await until(stopped, 'Silent capture did not release the tab', 9000);
    assert.match(await popup('document.querySelector("#error").textContent'), /No audio arrived/);
    await page.evaluate(() => window.sound.resume());
    await click('#start-btn');
    await until(() => popup('!document.querySelector("#stop-btn").hidden'), 'Restart failed');
    await page.goto(shorts ? 'https://www.youtube.com/watch?v=local' : url + 'next');
    await until(stopped, 'Capture survived navigation');
    console.log('PASS: recognition failure, Stop, silent startup, restart and navigation');
}

(async () => {
    const context = await chromium.launchPersistentContext('', {
        executablePath, headless: true,
        // Muting the browser zeroes the captured samples. Disable hardware output instead.
        ignoreDefaultArgs: ['--mute-audio'],
        args: ['--disable-audio-output', '--enable-unsafe-extension-debugging',
            '--disable-extensions-except=' + extension, '--load-extension=' + extension]
    });
    try {
        await run(context);
    } finally {
        await context.close();
    }
})().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
