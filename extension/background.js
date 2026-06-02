let creating; // A global promise to avoid concurrency issues

async function setupOffscreenDocument(path) {
    // Check all windows controlled by the service worker to see if one 
    // of them is the offscreen document with the given path
    const offscreenUrl = chrome.runtime.getURL(path);
    const existingContexts = await chrome.runtime.getContexts({
        contextTypes: ['OFFSCREEN_DOCUMENT'],
        documentUrls: [offscreenUrl]
    });

    if (existingContexts.length > 0) {
        return;
    }

    // create offscreen document
    if (creating) {
        await creating;
    } else {
        creating = chrome.offscreen.createDocument({
            url: path,
            reasons: ['USER_MEDIA'],
            justification: 'Recording from tab'
        });
        await creating;
        creating = null;
    }
}

async function sendStreamIdToOffscreen(streamId) {
    await chrome.runtime.sendMessage({
        target: 'offscreen',
        type: 'start-recording',
        data: streamId
    });
}

// Listen for messages from the popup
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (message.type === 'start-capture') {
        (async () => {
            await setupOffscreenDocument('offscreen.html');

            // Get the active tab in the current window
            const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
            if (!tab) {
                console.error("No active tab found");
                return;
            }

            // Get a MediaStreamId
            chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id }, (streamId) => {
                if (chrome.runtime.lastError) {
                    console.error(chrome.runtime.lastError);
                    return;
                }
                sendStreamIdToOffscreen(streamId);
            });

            sendResponse({ status: 'started' });
        })();
        return true; // Keep the message channel open for async response
    } else if (message.type === 'stop-capture') {
        chrome.runtime.sendMessage({
            target: 'offscreen',
            type: 'stop-recording'
        });
        // We might also want to close the offscreen document to save resources
        chrome.offscreen.closeDocument();
        sendResponse({ status: 'stopped' });
    }
});
