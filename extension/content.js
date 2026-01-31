/**
 * Manga Translator - Content Script
 * Shows translation overlays on the page.
 */

(function() {
    'use strict';
    
    // Prevent double initialization
    if (window.__mangaTranslatorLoaded) return;
    window.__mangaTranslatorLoaded = true;
    
    let overlayContainer = null;
    let isTranslating = false;
    
    // Listen for messages from background script
    chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
        try {
            if (message.action === 'showTranslations') {
                showTranslations(message.translations, message.imageWidth, message.imageHeight);
                sendResponse({ success: true });
            }
            else if (message.action === 'showError') {
                showNotification('Error: ' + message.error, 'error');
                sendResponse({ success: true });
            }
            else if (message.action === 'showLoading') {
                showLoading();
                sendResponse({ success: true });
            }
            else if (message.action === 'hideLoading') {
                hideLoading();
                sendResponse({ success: true });
            }
            else if (message.action === 'clearOverlays') {
                clearOverlays();
                sendResponse({ success: true });
            }
            else if (message.action === 'ping') {
                sendResponse({ success: true, loaded: true });
            }
        } catch (e) {
            console.error('[MangaTranslator] Error handling message:', e);
            sendResponse({ success: false, error: e.message });
        }
        return true;
    });
    
    function showTranslations(translations, imgWidth, imgHeight) {
        clearOverlays();
        hideLoading();
        
        if (!translations || translations.length === 0) {
            showNotification('No text detected on screen', 'info');
            return;
        }
        
        overlayContainer = document.createElement('div');
        overlayContainer.id = 'manga-translator-overlays';
        overlayContainer.style.cssText = `
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            pointer-events: none;
            z-index: 999999;
        `;
        document.body.appendChild(overlayContainer);
        
        const scaleX = window.innerWidth / imgWidth;
        const scaleY = window.innerHeight / imgHeight;
        
        translations.forEach((t, index) => {
            const overlay = createTranslationOverlay(t, scaleX, scaleY, index);
            overlayContainer.appendChild(overlay);
        });
        
        const closeBtn = document.createElement('button');
        closeBtn.textContent = 'X Clear Translations';
        closeBtn.style.cssText = `
            position: fixed;
            top: 10px;
            right: 10px;
            padding: 10px 20px;
            background: rgba(99, 102, 241, 0.95);
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 14px;
            font-weight: bold;
            cursor: pointer;
            pointer-events: auto;
            z-index: 1000000;
            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        `;
        closeBtn.onclick = clearOverlays;
        overlayContainer.appendChild(closeBtn);
        
        showNotification('Translated ' + translations.length + ' text regions', 'success');
    }
    
    function createTranslationOverlay(translation, scaleX, scaleY, index) {
        const bbox = translation.bbox;
        const original = translation.original;
        const translated = translation.translated;
        const x = bbox[0], y = bbox[1], w = bbox[2], h = bbox[3];
        
        const scaledX = x * scaleX;
        const scaledY = y * scaleY;
        const scaledW = w * scaleX;
        const scaledH = h * scaleY;
        
        const overlay = document.createElement('div');
        overlay.className = 'mt-translation-overlay';
        overlay.style.cssText = 
            'position: fixed;' +
            'left: ' + scaledX + 'px;' +
            'top: ' + scaledY + 'px;' +
            'min-width: ' + scaledW + 'px;' +
            'min-height: ' + scaledH + 'px;' +
            'background: rgba(255, 255, 255, 0.95);' +
            'border: 2px solid #6366f1;' +
            'border-radius: 4px;' +
            'padding: 4px 8px;' +
            'font-family: Arial, sans-serif;' +
            'font-size: ' + Math.max(12, Math.min(18, scaledH * 0.6)) + 'px;' +
            'color: #1f2937;' +
            'display: flex;' +
            'align-items: center;' +
            'justify-content: center;' +
            'text-align: center;' +
            'pointer-events: auto;' +
            'cursor: pointer;' +
            'box-shadow: 0 2px 8px rgba(0,0,0,0.2);' +
            'overflow: hidden;' +
            'word-wrap: break-word;' +
            'line-height: 1.3;' +
            'z-index: ' + (999999 - index) + ';';
        
        overlay.textContent = translated || original || '???';
        
        let showingOriginal = false;
        overlay.onclick = function(e) {
            e.stopPropagation();
            showingOriginal = !showingOriginal;
            overlay.textContent = showingOriginal ? (original || '???') : (translated || original || '???');
            overlay.style.background = showingOriginal ? 'rgba(254, 243, 199, 0.95)' : 'rgba(255, 255, 255, 0.95)';
        };
        
        overlay.title = 'Original: ' + original + '\n\nClick to toggle';
        
        return overlay;
    }
    
    function clearOverlays() {
        if (overlayContainer) {
            overlayContainer.remove();
            overlayContainer = null;
        }
        var elements = document.querySelectorAll('#manga-translator-overlays, .mt-translation-overlay');
        for (var i = 0; i < elements.length; i++) {
            elements[i].remove();
        }
    }
    
    function showLoading() {
        hideLoading();
        
        var loading = document.createElement('div');
        loading.id = 'manga-translator-loading';
        loading.innerHTML = 
            '<div style="display:flex;flex-direction:column;align-items:center;gap:15px;">' +
            '<div style="width:50px;height:50px;border:4px solid rgba(255,255,255,0.3);border-top-color:white;border-radius:50%;animation:mt-spin 1s linear infinite;"></div>' +
            '<div style="font-size:16px;font-weight:bold;">Translating...</div>' +
            '</div>' +
            '<style>@keyframes mt-spin{to{transform:rotate(360deg);}}</style>';
        loading.style.cssText = 
            'position:fixed;top:0;left:0;width:100vw;height:100vh;' +
            'background:rgba(0,0,0,0.7);display:flex;align-items:center;' +
            'justify-content:center;color:white;font-family:Arial,sans-serif;z-index:9999999;';
        
        document.body.appendChild(loading);
    }
    
    function hideLoading() {
        var loading = document.getElementById('manga-translator-loading');
        if (loading) loading.remove();
    }
    
    function showNotification(message, type) {
        var existing = document.querySelectorAll('.mt-notification');
        for (var i = 0; i < existing.length; i++) {
            existing[i].remove();
        }
        
        var colors = { success: '#10b981', error: '#ef4444', info: '#6366f1' };
        
        var notification = document.createElement('div');
        notification.className = 'mt-notification';
        notification.textContent = message;
        notification.style.cssText = 
            'position:fixed;bottom:20px;left:50%;transform:translateX(-50%);' +
            'padding:12px 24px;background:' + (colors[type] || colors.info) + ';' +
            'color:white;border-radius:8px;font-family:Arial,sans-serif;' +
            'font-size:14px;font-weight:500;z-index:10000000;box-shadow:0 4px 12px rgba(0,0,0,0.3);';
        
        document.body.appendChild(notification);
        
        setTimeout(function() {
            notification.style.opacity = '0';
            notification.style.transition = 'opacity 0.3s';
            setTimeout(function() { notification.remove(); }, 300);
        }, 3000);
    }
    
    console.log('[MangaTranslator] Content script loaded');
})();
