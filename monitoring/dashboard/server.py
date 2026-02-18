"""
FastAPI dashboard server for real-time monitoring.

Serves WebSocket updates and REST endpoints for dashboard UI.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from fastapi import (
    APIRouter,
    FastAPI,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from ..alerts.notifier import AlertNotifier
from ..telemetry.collector import MetricsCollector


class MetricsSnapshot(BaseModel):
    """Metrics data model."""

    timestamp: str
    hands_total: int
    hands_per_second: float
    profit_bb: float
    profit_bb_per_100: float
    win_rate: float
    memory_mb: float
    cpu_percent: float
    gpu_percent: Optional[float]
    api_credits_remaining: float
    model_latency_ms: float
    error_rate: float


class AlertSnapshot(BaseModel):
    """Alert data model."""

    timestamp: str
    total: int
    critical: int
    warnings: int
    recent: list[dict]


class DashboardMetrics(BaseModel):
    """Complete dashboard metrics."""

    timestamp: str
    metrics: MetricsSnapshot
    alerts: AlertSnapshot
    status: str


class Dashboard:
    """Dashboard data provider."""

    def __init__(
        self,
        metrics_collector: MetricsCollector,
        alert_notifier: AlertNotifier,
    ) -> None:
        """
        Initialize dashboard.

        Args:
            metrics_collector: Metrics collector instance
            alert_notifier: Alert notifier instance
        """
        self.metrics_collector = metrics_collector
        self.alert_notifier = alert_notifier

    def get_current_metrics(self) -> DashboardMetrics:
        """Get current metrics snapshot."""
        summary = self.metrics_collector.get_summary_statistics()
        perf = summary.get("performance") or {}
        sys = summary.get("system") or {}
        alerts = self.alert_notifier.get_alert_summary()

        metrics_snapshot = MetricsSnapshot(
            timestamp=datetime.utcnow().isoformat(),
            hands_total=perf.get("hands_total", 0),
            hands_per_second=perf.get("hands_per_second", 0.0),
            profit_bb=perf.get("profit_bb", 0.0),
            profit_bb_per_100=perf.get("profit_bb_per_100", 0.0),
            win_rate=perf.get("win_rate", 0.0),
            memory_mb=sys.get("memory_mb", 0.0),
            cpu_percent=sys.get("cpu_percent", 0.0),
            gpu_percent=sys.get("gpu_percent"),
            api_credits_remaining=sys.get("api_credits_remaining", 0.0),
            model_latency_ms=sys.get("model_latency_ms", 0.0),
            error_rate=sys.get("error_rate", 0.0),
        )

        alert_snapshot = AlertSnapshot(
            timestamp=datetime.utcnow().isoformat(),
            total=alerts.get("total_alerts", 0),
            critical=alerts.get("critical", 0),
            warnings=alerts.get("warnings", 0),
            recent=[a.to_dict() for a in self.alert_notifier.alert_history[-10:]],
        )

        return DashboardMetrics(
            timestamp=datetime.utcnow().isoformat(),
            metrics=metrics_snapshot,
            alerts=alert_snapshot,
            status="running",
        )


class DashboardServer:
    """
    FastAPI server for real-time monitoring dashboard.

    Provides REST API and WebSocket endpoints for dashboard client.
    """

    def __init__(
        self,
        metrics_collector: MetricsCollector,
        alert_notifier: AlertNotifier,
        host: str = "0.0.0.0",
        port: int = 8000,
    ) -> None:
        """
        Initialize dashboard server.

        Args:
            metrics_collector: Metrics collector instance
            alert_notifier: Alert notifier instance
            host: Server host
            port: Server port
        """
        self.host = host
        self.port = port
        self.dashboard = Dashboard(metrics_collector, alert_notifier)

        self.app = FastAPI(title="lisaloop Dashboard")
        self._setup_cors()
        self._setup_routes()

        self.connected_clients: set[WebSocket] = set()

    def _setup_cors(self) -> None:
        """Configure CORS middleware."""
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    def _setup_routes(self) -> None:
        """Setup API routes."""
        router = APIRouter()

        @router.get("/health", tags=["health"])
        async def health_check() -> dict[str, str]:
            """Health check endpoint."""
            return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}

        @router.get("/metrics", response_model=DashboardMetrics, tags=["metrics"])
        async def get_metrics() -> DashboardMetrics:
            """Get current metrics snapshot."""
            return self.dashboard.get_current_metrics()

        @router.get("/metrics/history", tags=["metrics"])
        async def get_metrics_history(window: str = "1h") -> dict[str, Any]:
            """Get historical metrics data."""
            collector = self.dashboard.metrics_collector
            return {
                "window": window,
                "hands_per_second": collector.metrics_history.get("hands_per_second", []),
                "profit_bb_per_100": collector.metrics_history.get("profit_bb_per_100", []),
                "model_latency": collector.metrics_history.get("model_latency", []),
                "memory_usage": collector.metrics_history.get("memory_usage", []),
            }

        @router.get("/alerts", tags=["alerts"])
        async def get_alerts() -> dict[str, Any]:
            """Get alert summary."""
            summary = self.dashboard.alert_notifier.get_alert_summary()
            return {
                **summary,
                "recent": [
                    a.to_dict()
                    for a in self.dashboard.alert_notifier.alert_history[-20:]
                ],
            }

        @router.post("/alerts/{alert_id}/acknowledge", tags=["alerts"])
        async def acknowledge_alert(alert_id: str) -> dict[str, str]:
            """Acknowledge alert."""
            self.dashboard.alert_notifier.acknowledge_alert(alert_id)
            return {"status": "acknowledged", "alert_id": alert_id}

        @router.get("/prometheus", tags=["metrics"])
        async def prometheus_metrics() -> str:
            """Get metrics in Prometheus format."""
            return self.dashboard.metrics_collector.get_prometheus_metrics()

        @router.get("/", response_class=HTMLResponse, tags=["ui"])
        async def dashboard_ui() -> str:
            """Serve dashboard UI."""
            return self._get_dashboard_html()

        @router.websocket("/ws/metrics")
        async def websocket_metrics(websocket: WebSocket) -> None:
            """WebSocket endpoint for real-time metrics."""
            await websocket.accept()
            self.connected_clients.add(websocket)

            try:
                while True:
                    # Receive any message to keep connection alive
                    await websocket.receive_text()

                    # Send current metrics
                    metrics = self.dashboard.get_current_metrics()
                    await websocket.send_json(metrics.model_dump())

            except WebSocketDisconnect:
                self.connected_clients.discard(websocket)
            except Exception:
                self.connected_clients.discard(websocket)

        self.app.include_router(router)

    def _get_dashboard_html(self) -> str:
        """Generate dashboard HTML."""
        return """
        <!DOCTYPE html>
        <html>
        <head>
            <title>lisaloop Dashboard</title>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                * { margin: 0; padding: 0; box-sizing: border-box; }
                body {
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto;
                    background: #0f1419;
                    color: #e0e0e0;
                    padding: 20px;
                }
                .container {
                    max-width: 1400px;
                    margin: 0 auto;
                }
                h1 {
                    margin-bottom: 30px;
                    color: #fff;
                }
                .grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                    gap: 20px;
                    margin-bottom: 30px;
                }
                .card {
                    background: #1e2329;
                    border: 1px solid #404854;
                    border-radius: 8px;
                    padding: 20px;
                }
                .card h3 {
                    font-size: 12px;
                    color: #a0a8b8;
                    margin-bottom: 10px;
                    text-transform: uppercase;
                }
                .card .value {
                    font-size: 28px;
                    font-weight: 600;
                    color: #fff;
                }
                .card .unit {
                    font-size: 14px;
                    color: #a0a8b8;
                    margin-top: 5px;
                }
                .status-ok { color: #0cce6b; }
                .status-warning { color: #ff9800; }
                .status-critical { color: #f44336; }
                .alerts {
                    background: #1e2329;
                    border: 1px solid #404854;
                    border-radius: 8px;
                    padding: 20px;
                }
                .alert-item {
                    padding: 10px;
                    margin: 10px 0;
                    border-left: 4px solid #404854;
                    border-radius: 4px;
                }
                .alert-critical {
                    background: rgba(244, 67, 54, 0.1);
                    border-color: #f44336;
                }
                .alert-warning {
                    background: rgba(255, 152, 0, 0.1);
                    border-color: #ff9800;
                }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>lisaloop Poker Agent Dashboard</h1>

                <div class="grid" id="metrics">
                    <div class="card">
                        <h3>Hands Played</h3>
                        <div class="value" id="hands-total">0</div>
                        <div class="unit">hands</div>
                    </div>

                    <div class="card">
                        <h3>Hands/Second</h3>
                        <div class="value" id="hands-per-sec">0.0</div>
                        <div class="unit">hands/sec</div>
                    </div>

                    <div class="card">
                        <h3>Profit (BB/100)</h3>
                        <div class="value" id="profit-bb100">0.00</div>
                        <div class="unit">BB/100</div>
                    </div>

                    <div class="card">
                        <h3>Win Rate</h3>
                        <div class="value" id="win-rate">0.0%</div>
                        <div class="unit">of hands</div>
                    </div>

                    <div class="card">
                        <h3>Memory Usage</h3>
                        <div class="value" id="memory">0</div>
                        <div class="unit">MB</div>
                    </div>

                    <div class="card">
                        <h3>Model Latency</h3>
                        <div class="value" id="latency">0</div>
                        <div class="unit">ms</div>
                    </div>
                </div>

                <div class="alerts">
                    <h2 style="margin-bottom: 20px;">Active Alerts</h2>
                    <div id="alerts-list">
                        <p style="color: #a0a8b8;">No active alerts</p>
                    </div>
                </div>
            </div>

            <script>
                const ws = new WebSocket('ws://' + window.location.host + '/ws/metrics');

                ws.onmessage = function(event) {
                    const data = JSON.parse(event.data);
                    const m = data.metrics;

                    document.getElementById('hands-total').textContent = m.hands_total;
                    document.getElementById('hands-per-sec').textContent = m.hands_per_second.toFixed(1);
                    document.getElementById('profit-bb100').textContent = m.profit_bb_per_100.toFixed(2);
                    document.getElementById('win-rate').textContent = (m.win_rate * 100).toFixed(1) + '%';
                    document.getElementById('memory').textContent = m.memory_mb.toFixed(0);
                    document.getElementById('latency').textContent = m.model_latency_ms.toFixed(0);

                    const alertsList = document.getElementById('alerts-list');
                    if (data.alerts.recent.length > 0) {
                        alertsList.innerHTML = data.alerts.recent.map(a => `
                            <div class="alert-item alert-${a.level}">
                                <strong>${a.title}</strong>
                                <p>${a.message}</p>
                            </div>
                        `).join('');
                    }
                };

                ws.onerror = function() {
                    console.log('Dashboard WebSocket connection error');
                };
            </script>
        </body>
        </html>
        """

    async def broadcast_metrics(self) -> None:
        """Broadcast metrics to all connected WebSocket clients."""
        metrics = self.dashboard.get_current_metrics()

        disconnected = set()
        for client in self.connected_clients:
            try:
                await client.send_json(metrics.model_dump())
            except Exception:
                disconnected.add(client)

        self.connected_clients -= disconnected

    def start(self) -> None:
        """Start dashboard server."""
        import uvicorn

        uvicorn.run(
            self.app,
            host=self.host,
            port=self.port,
            log_level="info",
        )
