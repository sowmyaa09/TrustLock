
import json
from threading import RLock
from time import perf_counter_ns
from datetime import datetime, timezone
from typing import List, Callable

from .schema import TelemetryEvent, validate_telemetry_event


def is_valid_session_id(session_id: object) -> bool:
    return isinstance(session_id, str) and bool(session_id.strip())


def require_session_id(session_id: object) -> str:
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty, non-whitespace string.")
    return session_id


class TelemetryLogger:
    """Collector and audit logger for structured telemetry events."""

    def __init__(self):
        self._events: List[TelemetryEvent] = []
        self._listeners: List[Callable[[TelemetryEvent], None]] = []
        self._lock = RLock()
        self._last_monotonic_ns = 0

    def log(self, event: TelemetryEvent) -> TelemetryEvent:
        """Record an event with its actual collection timestamp."""

        validate_telemetry_event(event)
        with self._lock:
            event.timestamp = datetime.now(timezone.utc).isoformat()
            event.monotonic_ns = max(
                perf_counter_ns(),
                self._last_monotonic_ns + 1,
            )
            self._last_monotonic_ns = event.monotonic_ns
            stored_event = event.model_copy(deep=True)
            self._events.append(stored_event)
            listeners = tuple(self._listeners)

        for listener in listeners:
            try:
                listener(stored_event.model_copy(deep=True))
            except Exception as e:
                print(f"[TelemetryLogger Warning] Listener error: {e}")

        return event

    def subscribe(self, listener: Callable[[TelemetryEvent], None]) -> None:
        """Register a callback for real-time event streaming."""
        with self._lock:
            self._listeners.append(listener)

    def get_events(self, session_id: str) -> List[TelemetryEvent]:
        """Retrieve detached events for exactly one validated session."""
        require_session_id(session_id)
        with self._lock:
            events = [event for event in self._events if event.session_id == session_id]
            return [event.model_copy(deep=True) for event in events]

    def get_all_events(self) -> List[TelemetryEvent]:
        """Retrieve detached events across sessions through an explicit API."""
        with self._lock:
            return [event.model_copy(deep=True) for event in self._events]

    def clear(self) -> None:
        """Clear recorded events."""
        with self._lock:
            self._events.clear()

    def export_json(self, session_id: str) -> str:
        """Export one session's telemetry events as a JSON array."""
        events = self.get_events(session_id)
        return json.dumps(
            [e.model_dump() for e in events],
            indent=2
        )
