"""Class names recorded by previously saved TabPFN-3.5 estimators."""

from .._tabpfn_shared.cache import (
    KVCacheEntry,
    QuantizedKVCacheEntry,
    TabPFNCache as TabPFNV3p5Cache,
)

__all__ = ["KVCacheEntry", "QuantizedKVCacheEntry", "TabPFNV3p5Cache"]
