"""
utils/serialization.py: Fast serialization with compression.

Provides efficient serialization using msgpack, orjson, and lz4 compression
for game states, decisions, and transaction logs.
"""

from __future__ import annotations

from typing import Any, Optional, TypeVar
import zlib

T = TypeVar("T")


class FastSerializer:
    """High-performance serialization with compression."""
    
    # Compression method
    COMPRESSION_NONE = "none"
    COMPRESSION_ZLIB = "zlib"
    COMPRESSION_LZ4 = "lz4"
    
    def __init__(
        self,
        compression: str = COMPRESSION_ZLIB,
        compression_level: int = 6,
    ) -> None:
        """Initialize serializer."""
        self.compression = compression
        self.compression_level = compression_level
    
    def serialize(
        self,
        data: Any,
        compress: bool = True,
        use_orjson: bool = True,
    ) -> bytes:
        """Serialize data to bytes."""
        # Choose serialization method
        try:
            if use_orjson:
                import orjson
                serialized = orjson.dumps(data)
            else:
                import json
                serialized = json.dumps(data).encode("utf-8")
        except ImportError:
            import json
            serialized = json.dumps(data).encode("utf-8")
        
        # Apply compression
        if compress:
            serialized = self._compress(serialized)
        
        return serialized
    
    def deserialize(
        self,
        data: bytes,
        decompress: bool = True,
        use_orjson: bool = True,
    ) -> Any:
        """Deserialize bytes to data."""
        # Decompress if needed
        if decompress:
            data = self._decompress(data)
        
        # Deserialize
        try:
            if use_orjson:
                import orjson
                return orjson.loads(data)
            else:
                import json
                return json.loads(data.decode("utf-8"))
        except ImportError:
            import json
            return json.loads(data.decode("utf-8"))
    
    def serialize_msgpack(self, data: Any, compress: bool = True) -> bytes:
        """Serialize using msgpack (more efficient for structured data)."""
        try:
            import msgpack
            serialized = msgpack.packb(data, use_bin_type=True)
        except ImportError:
            return self.serialize(data, compress=compress, use_orjson=True)
        
        if compress:
            serialized = self._compress(serialized)
        
        return serialized
    
    def deserialize_msgpack(self, data: bytes, decompress: bool = True) -> Any:
        """Deserialize msgpack."""
        if decompress:
            data = self._decompress(data)
        
        try:
            import msgpack
            return msgpack.unpackb(data, raw=False)
        except ImportError:
            return self.deserialize(data, decompress=False, use_orjson=True)
    
    def _compress(self, data: bytes) -> bytes:
        """Apply compression."""
        if self.compression == self.COMPRESSION_NONE:
            return data
        
        elif self.compression == self.COMPRESSION_ZLIB:
            return zlib.compress(data, self.compression_level)
        
        elif self.compression == self.COMPRESSION_LZ4:
            try:
                import lz4.frame
                return lz4.frame.compress(data)
            except ImportError:
                return zlib.compress(data, self.compression_level)
        
        return data
    
    def _decompress(self, data: bytes) -> bytes:
        """Apply decompression."""
        if self.compression == self.COMPRESSION_NONE:
            return data
        
        elif self.compression == self.COMPRESSION_ZLIB:
            try:
                return zlib.decompress(data)
            except zlib.error:
                # Not compressed
                return data
        
        elif self.compression == self.COMPRESSION_LZ4:
            try:
                import lz4.frame
                return lz4.frame.decompress(data)
            except ImportError:
                try:
                    return zlib.decompress(data)
                except zlib.error:
                    return data
        
        return data


class GameStateSerializer:
    """Specialized serializer for game states."""
    
    def __init__(self) -> None:
        """Initialize game state serializer."""
        self.base_serializer = FastSerializer()
    
    def serialize(self, game_state: Any) -> bytes:
        """Serialize game state."""
        # Convert to dictionary representation
        state_dict = {
            "game_type": getattr(game_state, "game_type", ""),
            "position": getattr(game_state, "position", 0),
            "hole_cards": getattr(game_state, "hole_cards", []),
            "board": getattr(game_state, "board", []),
            "pot": getattr(game_state, "pot", 0.0),
            "to_call": getattr(game_state, "to_call", 0.0),
            "stack": getattr(game_state, "stack", 0.0),
        }
        
        return self.base_serializer.serialize_msgpack(state_dict)
    
    def deserialize(self, data: bytes) -> Any:
        """Deserialize game state."""
        return self.base_serializer.deserialize_msgpack(data)


class TransactionLogSerializer:
    """Serializer for transaction logs."""
    
    def __init__(self) -> None:
        """Initialize transaction log serializer."""
        self.base_serializer = FastSerializer()
    
    def serialize_batch(self, transactions: list[dict[str, Any]]) -> bytes:
        """Serialize batch of transactions."""
        return self.base_serializer.serialize_msgpack(transactions)
    
    def deserialize_batch(self, data: bytes) -> list[dict[str, Any]]:
        """Deserialize batch of transactions."""
        return self.base_serializer.deserialize_msgpack(data)
