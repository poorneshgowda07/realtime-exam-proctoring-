/**
 * API Client for Examination Malpractice Detection System
 * Handles all communication with backend
 */

const API_BASE_URL = (window.location.origin.includes(':8000') || (window.location.hostname === 'localhost' && window.location.port === '8000')) ? 'http://localhost:5000' : window.location.origin;
const API_TIMEOUT = 30000; // 30 seconds

class APIClient {
    constructor(baseURL = API_BASE_URL) {
        this.baseURL = baseURL;
        this.timeout = API_TIMEOUT;
    }

    /**
     * Fetch wrapper with timeout
     */
    async fetch(endpoint, options = {}) {
        const url = `${this.baseURL}${endpoint}`;
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), this.timeout);

        try {
            const response = await fetch(url, {
                ...options,
                signal: controller.signal,
                headers: {
                    'Content-Type': 'application/json',
                    ...options.headers,
                },
            });

            clearTimeout(timeoutId);

            if (!response.ok) {
                throw new Error(`API Error: ${response.status} ${response.statusText}`);
            }

            return await response.json();
        } catch (error) {
            clearTimeout(timeoutId);
            console.error('API Error:', error);
            throw error;
        }
    }

    /**
     * Image Detection
     * POST /detect/image
     */
    async detectImage(file, confidence = 0.5) {
        const formData = new FormData();
        formData.append('file', file);
        formData.append('confidence', confidence);

        const response = await fetch(`${this.baseURL}/detect/image`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            throw new Error(`Image detection failed: ${response.statusText}`);
        }

        return await response.json();
    }

    /**
     * Video Detection
     * POST /detect/video
     */
    async detectVideo(file, confidence = 0.5) {
        const formData = new FormData();
        formData.append('file', file);
        formData.append('confidence', confidence);

        const response = await fetch(`${this.baseURL}/detect/video`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            throw new Error(`Video detection failed: ${response.statusText}`);
        }

        return await response.json();
    }

    /**
     * Live Stream
     * GET /detect/stream/<camera_id>
     */
    streamLiveVideo(cameraId) {
        return `${this.baseURL}/detect/stream/${cameraId}`;
    }

    /**
     * Get Detection Logs
     * GET /logs
     */
    async getLogs(options = {}) {
        const params = new URLSearchParams({
            limit: options.limit || 100,
            offset: options.offset || 0,
            class_filter: options.classFilter || '',
            date_from: options.dateFrom || '',
            date_to: options.dateTo || '',
        });

        return await this.fetch(`/logs?${params.toString()}`);
    }

    /**
     * Get System Settings
     * GET /settings
     */
    async getSettings() {
        return await this.fetch('/settings');
    }

    /**
     * Update System Settings
     * POST /settings/update
     */
    async updateSettings(settings) {
        return await this.fetch('/settings/update', {
            method: 'POST',
            body: JSON.stringify(settings),
        });
    }

    /**
     * Health Check
     * GET /health
     */
    async getHealth() {
        return await this.fetch('/health');
    }

    /**
     * Download processed file
     * GET /output/<type>/<filename>
     */
    downloadFile(type, filename) {
        return `${this.baseURL}/output/${type}/${filename}`;
    }
}

// Global API instance
const api = new APIClient();

/**
 * Error Handler Utility
 */
function handleAPIError(error, defaultMessage = 'An error occurred') {
    console.error('Error:', error);

    let message = defaultMessage;
    if (error.message) {
        message = error.message;
    }

    showAlert(message, 'danger');
}

/**
 * Toast Notification
 */
function showAlert(message, type = 'info') {
    const alertDiv = document.createElement('div');
    alertDiv.className = `alert alert-${type} alert-dismissible fade show`;
    alertDiv.role = 'alert';
    alertDiv.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;

    const container = document.querySelector('.container-fluid') || document.body;
    container.insertBefore(alertDiv, container.firstChild);

    // Auto-dismiss after 5 seconds
    setTimeout(() => {
        alertDiv.remove();
    }, 5000);
}

/**
 * Show detection notification
 */
function showDetectionNotification(detection) {
    const toast = new bootstrap.Toast(document.getElementById('alertToast'));
    const message = `${detection.class.toUpperCase()} detected with ${(detection.confidence * 100).toFixed(1)}% confidence`;
    document.getElementById('toastMessage').textContent = message;
    toast.show();
}

/**
 * Format timestamp
 */
function formatTime(timestamp) {
    return new Date(timestamp).toLocaleString();
}

/**
 * Format file size
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round((bytes / Math.pow(k, i)) * 100) / 100 + ' ' + sizes[i];
}

/**
 * Generate UUID
 */
function generateUUID() {
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function (c) {
        const r = (Math.random() * 16) | 0;
        const v = c === 'x' ? r : (r & 0x3) | 0x8;
        return v.toString(16);
    });
}

/**
 * Debounce function
 */
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

/**
 * Throttle function
 */
function throttle(func, limit) {
    let inThrottle;
    return function (...args) {
        if (!inThrottle) {
            func.apply(this, args);
            inThrottle = true;
            setTimeout(() => (inThrottle = false), limit);
        }
    };
}
