"""Abstract TransportFabric interface for SPEC-NET."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from specnet.core.types import ArchitectureMode, NetworkConditions, StreamClass


@dataclass(slots=True)
class StreamHandle:
    """Handle representing an in-flight transport stream."""

    stream_id: str
    stream_class: StreamClass
    tool_name: str
    payload_bytes: int
    cancelled: bool = False
    bytes_transmitted: int = 0
    bytes_saved: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StreamTransferResult:
    """Measured outcome of a single transport stream round-trip."""

    stream_id: str
    stream_class: StreamClass
    architecture: ArchitectureMode
    network_ms: float
    queue_ms: float
    hol_penalty_ms: float
    handshake_ms: float
    total_transport_ms: float
    observed_rtt_ms: float
    ecn_ce_fraction: float
    hol_blocked: bool
    cancelled: bool
    bytes_sent: int
    bytes_saved: int
    bytes_wasted: int


class TransportFabric(ABC):
    """Abstract cross-layer transport interface supporting Emulated and Real QUIC/HTTP3 modes."""

    @property
    @abstractmethod
    def architecture(self) -> ArchitectureMode:
        """Currently active transport/scheduling architecture."""

    @property
    @abstractmethod
    def conditions(self) -> NetworkConditions:
        """Current link utilization, packet loss, and base RTT."""

    @abstractmethod
    def configure(
        self,
        *,
        architecture: ArchitectureMode | None = None,
        conditions: NetworkConditions | None = None,
    ) -> None:
        """Update active architecture or network impairment parameters."""

    @abstractmethod
    async def send_stream(
        self,
        stream_class: StreamClass,
        tool_name: str,
        payload_bytes: int = 2048,
        *,
        is_speculative: bool = False,
        headers: dict[str, str] | None = None,
    ) -> tuple[StreamHandle, StreamTransferResult]:
        """Transmit a request/response exchange on the appropriate stream class."""

    @abstractmethod
    async def reset_stream(self, handle: StreamHandle) -> StreamTransferResult:
        """Preempt an in-flight speculative stream (0-RTT RESET_STREAM in QUIC; drain/wait in TCP)."""

    @abstractmethod
    def active_stream_counts(self) -> dict[str, int]:
        """Return active stream counts per priority class."""
