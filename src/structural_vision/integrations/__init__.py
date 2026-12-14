"""Optional model-runtime bridges; importing these modules does not import model packages."""

from .vl_observer import (
    VL_OBSERVER_ADAPTER_ID,
    VL_OBSERVER_DEFAULT_REVISION,
    VL_OBSERVER_EVIDENCE_SCOPE,
    VL_OBSERVER_GROUND_LANGUAGE,
    VL_OBSERVER_REALIZER_ID,
    VL_OBSERVER_REPRESENTATION_ID,
    VLObserverAdapterRefused,
    VLObserverReceiptAdaptation,
    adapt_vl_observer_receipt,
    persist_vl_observer_receipt,
)
from .vli_qwen import (
    QWEN_ADAPTER_ID,
    QWEN_CAUSAL_CHECKPOINT_SCHEMA,
    QWEN_CAUSAL_HEAD_SCHEMA,
    QWEN_CURSOR_FAMILY,
    QWEN_HEAD_SET_ADAPTER_ID,
    QWEN_HEAD_SET_CURSOR_FAMILY,
    QwenCausalHeadSetAdapter,
    QwenCausalStateAdapter,
    QwenStateAdapterRefused,
)

__all__ = [
    "QWEN_ADAPTER_ID",
    "QWEN_CAUSAL_CHECKPOINT_SCHEMA",
    "QWEN_CAUSAL_HEAD_SCHEMA",
    "QWEN_CURSOR_FAMILY",
    "QWEN_HEAD_SET_ADAPTER_ID",
    "QWEN_HEAD_SET_CURSOR_FAMILY",
    "QwenCausalHeadSetAdapter",
    "QwenCausalStateAdapter",
    "QwenStateAdapterRefused",
    "VL_OBSERVER_ADAPTER_ID",
    "VL_OBSERVER_DEFAULT_REVISION",
    "VL_OBSERVER_EVIDENCE_SCOPE",
    "VL_OBSERVER_GROUND_LANGUAGE",
    "VL_OBSERVER_REALIZER_ID",
    "VL_OBSERVER_REPRESENTATION_ID",
    "VLObserverAdapterRefused",
    "VLObserverReceiptAdaptation",
    "adapt_vl_observer_receipt",
    "persist_vl_observer_receipt",
]
