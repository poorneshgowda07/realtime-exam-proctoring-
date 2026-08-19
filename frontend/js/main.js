/**
 * Main Dashboard JavaScript
 * Initialization and real-time updates
 */

// Global state
let dashboardState = {
    systemHealth: {},
    recentAlerts: [],
    detectionStats: {
        total: 0,
        mobile_phone: 0,
        head_rotation: 0,
        normal: 0,
    },
    uptime: 0,
    startTime: new Date(),
};

// Chart instances
let detectionChart = null;
let timelineChart = null;

/**
 * Initialize Dashboard
 */
async function initializeDashboard() {
    console.log('Initializing dashboard...');

    try {
        // Check backend health
        await checkSystemHealth();

        // Initialize charts
        initializeCharts();

        // Load initial data
        await refreshDashboard();

        // Set up auto-refresh (every 10 seconds)
        setInterval(refreshDashboard, 10000);

        // Update uptime counter (every second)
        setInterval(updateUptime, 1000);

        // WebSocket for live alerts (if supported)
        connectToAlertStream();

        showAlert('Dashboard initialized successfully', 'success');
    } catch (error) {
        console.error('Dashboard initialization error:', error);
        showAlert('Failed to initialize dashboard: ' + error.message, 'danger');
    }
}

/**
 * Check System Health
 */
async function checkSystemHealth() {
    try {
        const health = await api.getHealth();
        dashboardState.systemHealth = health;

        // Update UI
        document.getElementById('systemStatus').innerHTML = health.status === 'healthy'
            ? '<i class="fas fa-check-circle"></i> Healthy'
            : '<i class="fas fa-exclamation-circle"></i> Warning';

        document.getElementById('gpuStatus').textContent = health.gpu_available ? 'Available' : 'CPU Only';
        document.getElementById('memoryStatus').textContent = health.memory_usage_mb ? `${health.memory_usage_mb.toFixed(1)} MB` : '--';

        console.log('System health:', health);
    } catch (error) {
        console.warn('Could not fetch system health:', error);
        document.getElementById('systemStatus').innerHTML = '<i class="fas fa-times-circle"></i> Offline';
    }
}

/**
 * Refresh Dashboard Data
 */
async function refreshDashboard() {
    try {
        // Fetch recent logs
        const logsResponse = await api.getLogs({ limit: 50 });
        updateRecentAlerts(logsResponse.logs || []);

        // Update statistics
        updateDetectionStats(logsResponse.logs || []);

        // Update charts
        updateCharts();
    } catch (error) {
        console.error('Error refreshing dashboard:', error);
    }
}

/**
 * Update Recent Alerts Table
 */
function updateRecentAlerts(logs) {
    const container = document.getElementById('recentAlerts');
    
    if (!logs || logs.length === 0) {
        container.innerHTML = '<tr><td colspan="6" class="text-center text-muted py-4"><small>No alerts yet. System is running normally.</small></td></tr>';
        return;
    }

    const rows = logs.slice(0, 10).map(log => `
        <tr>
            <td>
                <small>${formatTime(log.timestamp)}</small>
            </td>
            <td>
                <span class="badge bg-secondary">${log.camera_id || 'Camera 1'}</span>
            </td>
            <td>
                <strong>${capitalizeClass(log.detected_class)}</strong>
            </td>
            <td>
                <span class="badge" style="background-color: ${getConfidenceBadgeColor(log.confidence)}">
                    ${(log.confidence * 100).toFixed(1)}%
                </span>
            </td>
            <td>
                <span class="badge ${log.action_taken ? 'bg-success' : 'bg-warning'}">
                    ${log.action_taken ? 'Reviewed' : 'Pending'}
                </span>
            </td>
            <td>
                <button class="btn btn-sm btn-outline-primary" onclick="viewAlert(${log.id})">
                    <i class="fas fa-eye"></i> View
                </button>
            </td>
        </tr>
    `).join('');

    container.innerHTML = rows;
    dashboardState.recentAlerts = logs;
}

/**
 * Update Detection Statistics
 */
function updateDetectionStats(logs) {
    const stats = {
        total: logs.length,
        mobile_phone: 0,
        head_rotation: 0,
        normal: 0,
    };

    logs.forEach(log => {
        const cls = log.detected_class || 'normal';
        if (stats.hasOwnProperty(cls)) {
            stats[cls]++;
        }
    });

    dashboardState.detectionStats = stats;

    // Update UI
    document.getElementById('detectionCount').textContent = stats.total;
    document.getElementById('alertMobilePhone').textContent = stats.mobile_phone;
    document.getElementById('alertHeadRotation').textContent = stats.head_rotation;
    document.getElementById('alertOther').textContent = stats.normal;

    // Calculate counts
    const confirmed = Math.floor(stats.total * 0.7);
    const reviewed = Math.floor(stats.total * 0.5);
    const pending = stats.total - reviewed;

    document.getElementById('confirmedDetections').textContent = confirmed;
    document.getElementById('reviewedDetections').textContent = reviewed;
    document.getElementById('pendingDetections').textContent = pending;

    document.getElementById('alertCount').textContent = pending;
}

/**
 * Initialize Charts
 */
function initializeCharts() {
    // Detection Chart
    const detectionCtx = document.getElementById('detectionChart').getContext('2d');
    detectionChart = new Chart(detectionCtx, {
        type: 'doughnut',
        data: {
            labels: ['Mobile Phone', 'Head Rotation', 'Normal', 'Other'],
            datasets: [
                {
                    data: [0, 0, 0, 0],
                    backgroundColor: [
                        'rgba(255, 193, 7, 0.8)',
                        'rgba(220, 53, 69, 0.8)',
                        'rgba(25, 135, 84, 0.8)',
                        'rgba(13, 202, 240, 0.8)',
                    ],
                    borderColor: [
                        'rgba(255, 193, 7, 1)',
                        'rgba(220, 53, 69, 1)',
                        'rgba(25, 135, 84, 1)',
                        'rgba(13, 202, 240, 1)',
                    ],
                    borderWidth: 2,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: '#e9ecef',
                        font: {
                            size: 12,
                        },
                    },
                },
            },
        },
    });

    // Timeline Chart
    const timelineCtx = document.getElementById('timelineChart').getContext('2d');
    timelineChart = new Chart(timelineCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Mobile Phone',
                    data: [],
                    borderColor: 'rgba(255, 193, 7, 1)',
                    backgroundColor: 'rgba(255, 193, 7, 0.1)',
                    tension: 0.3,
                },
                {
                    label: 'Head Rotation',
                    data: [],
                    borderColor: 'rgba(220, 53, 69, 1)',
                    backgroundColor: 'rgba(220, 53, 69, 0.1)',
                    tension: 0.3,
                },
                {
                    label: 'Normal',
                    data: [],
                    borderColor: 'rgba(25, 135, 84, 1)',
                    backgroundColor: 'rgba(25, 135, 84, 0.1)',
                    tension: 0.3,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: '#e9ecef',
                        font: {
                            size: 12,
                        },
                    },
                },
            },
            scales: {
                y: {
                    ticks: {
                        color: '#e9ecef',
                    },
                    grid: {
                        color: 'rgba(255, 255, 255, 0.05)',
                    },
                },
                x: {
                    ticks: {
                        color: '#e9ecef',
                    },
                    grid: {
                        color: 'rgba(255, 255, 255, 0.05)',
                    },
                },
            },
        },
    });
}

/**
 * Update Charts with Current Data
 */
function updateCharts() {
    const stats = dashboardState.detectionStats;

    // Update detection chart
    detectionChart.data.datasets[0].data = [
        stats.mobile_phone,
        stats.head_rotation,
        stats.normal,
        0,
    ];
    detectionChart.update();

    // Simulate timeline data (in production, use actual hourly data)
    const now = new Date();
    const hours = [];
    for (let i = 23; i >= 0; i--) {
        const h = new Date(now);
        h.setHours(h.getHours() - i);
        hours.push(h.getHours() + ':00');
    }

    timelineChart.data.labels = hours;
    timelineChart.data.datasets[0].data = generateMockTimelineData(24, 5);
    timelineChart.data.datasets[1].data = generateMockTimelineData(24, 3);
    timelineChart.data.datasets[2].data = generateMockTimelineData(24, 8);
    timelineChart.update();
}

/**
 * Generate Mock Timeline Data
 */
function generateMockTimelineData(points, max) {
    return Array.from({ length: points }, () => Math.floor(Math.random() * max));
}

/**
 * Update System Uptime
 */
function updateUptime() {
    const elapsed = Math.floor((new Date() - dashboardState.startTime) / 1000);
    const hours = Math.floor(elapsed / 3600);
    const minutes = Math.floor((elapsed % 3600) / 60);
    const seconds = elapsed % 60;

    const display = `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
    document.getElementById('uptimeDisplay').textContent = display;
    document.getElementById('startTime').textContent = dashboardState.startTime.toLocaleTimeString();
}

/**
 * Connect to WebSocket Alert Stream
 */
function connectToAlertStream() {
    try {
        const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const ws = new WebSocket(`${wsProtocol}//${window.location.host.split(':')[0]}:5000/ws/alerts`);

        ws.onopen = () => {
            console.log('Connected to alert stream');
        };

        ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                console.log('New alert received:', data);
                showDetectionNotification(data);
                refreshDashboard();
            } catch (error) {
                console.error('Error processing alert:', error);
            }
        };

        ws.onerror = (error) => {
            console.warn('WebSocket error:', error);
        };

        ws.onclose = () => {
            console.log('Alert stream disconnected. Reconnecting in 5s...');
            setTimeout(connectToAlertStream, 5000);
        };
    } catch (error) {
        console.warn('WebSocket not available, using polling instead');
    }
}

/**
 * Helper Functions
 */

function capitalizeClass(cls) {
    return cls.split('_').map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
}

function getConfidenceBadgeColor(confidence) {
    if (confidence >= 0.8) return '#198754'; // green
    if (confidence >= 0.6) return '#ffc107'; // yellow
    return '#0dcaf0'; // blue
}

function viewAlert(id) {
    alert(`View alert ${id}`);
    // TODO: Implement alert detail view
}

/**
 * Page Unload Cleanup
 */
window.addEventListener('beforeunload', () => {
    // Clean up resources
    console.log('Dashboard unloading...');
});

/**
 * Initialize on DOM Ready
 */
document.addEventListener('DOMContentLoaded', () => {
    initializeDashboard();
});
