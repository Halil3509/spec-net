"""Transport fabric implementations for SPEC-NET."""

from specnet.transport.base import StreamHandle, StreamTransferResult, TransportFabric
from specnet.transport.emulator import EmulatedTransportFabric
from specnet.transport.quic_real import RealQUICTransportFabric, is_aioquic_available

__all__ = [
    "EmulatedTransportFabric",
    "RealQUICTransportFabric",
    "StreamHandle",
    "StreamTransferResult",
    "TransportFabric",
    "is_aioquic_available",
]
