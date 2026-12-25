"""Dual-mode streaming LLM backend and Layer-7 speculative tool predictor."""

from specnet.predictor.llm_backend import (
    LLMBackendConfig,
    LLMStreamChunk,
    LLMToolCall,
    StreamingLLMClient,
)
from specnet.predictor.pattern_predictor import (
    CancelSpeculationEvent,
    SpeculativePrediction,
    SpeculativeToolPredictor,
)

__all__ = [
    "CancelSpeculationEvent",
    "LLMBackendConfig",
    "LLMStreamChunk",
    "LLMToolCall",
    "SpeculativePrediction",
    "SpeculativeToolPredictor",
    "StreamingLLMClient",
]
