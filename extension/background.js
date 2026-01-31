/**
 * Manga Translator - Background Service Worker
 * Handles screen capture using chrome.tabs.captureVisibleTab()
 */

const CONFIG = {
    serverUrl: 'http://127.0.0.1:8000'
};

// Handle messages
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (message.action === 'captureAndTranslate') {
        handleCaptureAndTranslate(sender.tab ? sender.tab.id : null)
            .then(result => sendResponse(result))
            .catch(error => {
                console.error('[MangaTranslator] Error:', error);
                sendResponse({ success: false, error: error.message });
            });
        return true;
    }
    
    if (message.action === 'checkServer') {
        checkServerStatus()
            .then(online => sendResponse({ online: online }))
            .catch(function() { sendResponse({ online: false }); });
        return true;
    }
    
    return false;
});

// Handle keyboard shortcut
chrome.commands.onCommand.addListener((command) => {
    if (command === 'translate-page') {
        chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
            if (tabs[0]) {
                handleCaptureAndTranslate(tabs[0].id);
            }
        });
    }
});

async function checkServerStatus() {
    try {
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 3000);
        const response = await fetch(CONFIG.serverUrl + '/api/health', {
            method: 'GET',
            signal: controller.signal
        });
        clearTimeout(timeoutId);
        return response.ok;
    } catch (e) {
        return false;
    }
}

/**
 * Ensure content script is loaded in the tab
 */
async function ensureContentScript(tabId) {
    try {
        // Try to ping the content script
        const response = await chrome.tabs.sendMessage(tabId, { action: 'ping' });
        if (response && response.loaded) {
            return true;
        }
    } catch (e) {
        // Content script not loaded, inject it
        console.log('[MangaTranslator] Injecting content script...');
    }
    
    try {
        await chrome.scripting.executeScript({
            target: { tabId: tabId },
            files: ['content.js']
        });
        // Wait a moment for script to initialize
        await new Promise(resolve => setTimeout(resolve, 100));
        return true;
    } catch (e) {
        console.error('[MangaTranslator] Failed to inject content script:', e);
        return false;
    }
}

/**
 * Capture visible tab and send to server for translation
 */
async function handleCaptureAndTranslate(tabId) {
    console.log('[MangaTranslator] Starting capture...');
    
    // Get current tab if not provided
    if (!tabId) {
        const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!tabs[0]) {
            throw new Error('No active tab found');
        }
        tabId = tabs[0].id;
    }
    
    // Ensure content script is loaded
    await ensureContentScript(tabId);
    
    // Show loading
    try {
        await chrome.tabs.sendMessage(tabId, { action: 'showLoading' });
    } catch (e) {
        console.log('[MangaTranslator] Could not show loading:', e.message);
    }
    
    try {
        // Capture the visible tab as PNG
        console.log('[MangaTranslator] Capturing tab...');
        const dataUrl = await chrome.tabs.captureVisibleTab(null, {
            format: 'png',
            quality: 100
        });
        
        if (!dataUrl) {
            throw new Error('Failed to capture screen');
        }
        
        console.log('[MangaTranslator] Screenshot captured');
        
        // Convert data URL to blob
        const response = await fetch(dataUrl);
        const blob = await response.blob();
        
        console.log('[MangaTranslator] Sending to server...');
        
        // Send to server
        const formData = new FormData();
        formData.append('file', blob, 'screenshot.png');
        formData.append('translation_engine', 'google');
        
        const serverResponse = await fetch(CONFIG.serverUrl + '/api/translate-screen', {
            method: 'POST',
            body: formData
        });
        
        if (!serverResponse.ok) {
            const errorText = await serverResponse.text();
            throw new Error('Server error ' + serverResponse.status + ': ' + errorText);
        }
        
        const result = await serverResponse.json();
        console.log('[MangaTranslator] Got result, translations:', result.translations ? result.translations.length : 0);
        
        // Hide loading
        try {
            await chrome.tabs.sendMessage(tabId, { action: 'hideLoading' });
        } catch (e) {}
        
        // Send results to content script
        if (result.success && result.translations && result.translations.length > 0) {
            try {
                await chrome.tabs.sendMessage(tabId, {
                    action: 'showTranslations',
                    translations: result.translations,
                    imageWidth: result.image_width,
                    imageHeight: result.image_height
                });
            } catch (e) {
                console.log('[MangaTranslator] Could not send translations:', e.message);
            }
        } else {
            try {
                await chrome.tabs.sendMessage(tabId, {
                    action: 'showError',
                    error: 'No text detected on screen'
                });
            } catch (e) {}
        }
        
        return result;
        
    } catch (error) {
        // Hide loading on error
        try {
            await chrome.tabs.sendMessage(tabId, { action: 'hideLoading' });
            await chrome.tabs.sendMessage(tabId, { action: 'showError', error: error.message });
        } catch (e) {}
        
        throw error;
    }
}
