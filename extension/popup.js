/**
 * Manga Translator - Popup Script
 */

document.addEventListener('DOMContentLoaded', function() {
    var statusDot = document.getElementById('statusDot');
    var statusText = document.getElementById('statusText');
    var translateBtn = document.getElementById('translateBtn');
    var clearBtn = document.getElementById('clearBtn');
    
    // Check server status
    chrome.runtime.sendMessage({ action: 'checkServer' }, function(response) {
        if (chrome.runtime.lastError) {
            statusDot.classList.add('offline');
            statusText.textContent = 'Extension error';
            return;
        }
        
        if (response && response.online) {
            statusDot.classList.add('online');
            statusText.textContent = 'Server Online';
            translateBtn.disabled = false;
        } else {
            statusDot.classList.add('offline');
            statusText.textContent = 'Server Offline';
            translateBtn.disabled = true;
        }
    });
    
    // Translate button
    translateBtn.addEventListener('click', function() {
        translateBtn.disabled = true;
        translateBtn.textContent = 'Translating...';
        
        // Trigger translation via background script
        chrome.runtime.sendMessage({ action: 'captureAndTranslate' }, function(response) {
            if (chrome.runtime.lastError) {
                console.error('Error:', chrome.runtime.lastError);
            }
            // Close popup
            window.close();
        });
    });
    
    // Clear button
    clearBtn.addEventListener('click', function() {
        chrome.tabs.query({ active: true, currentWindow: true }, function(tabs) {
            if (tabs[0]) {
                chrome.tabs.sendMessage(tabs[0].id, { action: 'clearOverlays' }, function() {
                    // Ignore errors
                    if (chrome.runtime.lastError) {}
                });
            }
            window.close();
        });
    });
});
