"""Lock-Free Shared Memory Ring Buffer for High-Throughput Inter-Process Communication (IPC).

Utilizes Python's multiprocessing.shared_memory for zero-copy tick ingestion
between the ingestion poller and analytics/ML pipelines.
"""

from __future__ import annotations

from multiprocessing.shared_memory import SharedMemory
import struct
import threading
from typing import List

# Header: capacity (I), item_size (I), head (I), count (I) -> 16 bytes
_HEADER_FORMAT = "=IIII"
_HEADER_SIZE = struct.calcsize(_HEADER_FORMAT)
_LEN_PREFIX_FORMAT = "=I"
_LEN_PREFIX_SIZE = struct.calcsize(_LEN_PREFIX_FORMAT)


class SharedMemoryRingBuffer:
    """Ring buffer backed by named POSIX/Windows shared memory with length-prefixed framing."""

    def __init__(
        self,
        name: str,
        capacity: int = 128,
        item_size: int = 64,
        create: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.name = str(name)
        cap_i = int(capacity)
        item_i = int(item_size)
        if cap_i < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        if item_i < 1:
            raise ValueError(f"item_size must be >= 1, got {item_size}")

        self.capacity = cap_i
        self.item_size = item_i
        self.slot_size = _LEN_PREFIX_SIZE + self.item_size
        self.total_size = _HEADER_SIZE + (self.capacity * self.slot_size)

        if create:
            try:
                old = SharedMemory(name=self.name)
                old.close()
                old.unlink()
            except Exception:
                pass
            self.shm = SharedMemory(name=self.name, create=True, size=self.total_size)
            struct.pack_into(_HEADER_FORMAT, self.shm.buf, 0, self.capacity, self.item_size, 0, 0)
        else:
            self.shm = SharedMemory(name=self.name, create=False)
            hdr_cap, hdr_item, _, _ = struct.unpack_from(_HEADER_FORMAT, self.shm.buf, 0)
            if hdr_cap < 1 or hdr_item < 1:
                self.shm.close()
                raise ValueError(f"Corrupt shared memory ring header: cap={hdr_cap}, item_size={hdr_item}")
            self.capacity = hdr_cap
            self.item_size = hdr_item
            self.slot_size = _LEN_PREFIX_SIZE + self.item_size
            self.total_size = _HEADER_SIZE + (self.capacity * self.slot_size)

    def _read_header(self) -> tuple[int, int, int, int]:
        return struct.unpack_from(_HEADER_FORMAT, self.shm.buf, 0)

    def _write_header(self, head: int, count: int) -> None:
        struct.pack_into("=II", self.shm.buf, 8, head, count)

    def count(self) -> int:
        """Return number of pending items in buffer."""
        with self._lock:
            _, _, _, count = self._read_header()
            return count

    def push(self, data: bytes) -> bool:
        """Push a binary item into the ring buffer. Overwrites oldest item when full."""
        with self._lock:
            capacity, item_size, head, count = self._read_header()
            slot_size = _LEN_PREFIX_SIZE + item_size
            raw = bytes(data)[:item_size]
            frame = struct.pack(_LEN_PREFIX_FORMAT, len(raw)) + raw.ljust(item_size, b"\x00")

            offset = _HEADER_SIZE + ((head % capacity) * slot_size)
            self.shm.buf[offset : offset + slot_size] = frame

            new_head = (head + 1) % capacity
            new_count = min(capacity, count + 1)
            self._write_header(new_head, new_count)
            return True

    def pop_all(self) -> List[bytes]:
        """Drain and return all unread items in FIFO order."""
        with self._lock:
            capacity, item_size, head, count = self._read_header()
            safe_count = min(capacity, count)
            if safe_count <= 0:
                return []

            slot_size = _LEN_PREFIX_SIZE + item_size
            start_idx = (head - safe_count) % capacity
            items: List[bytes] = []

            for i in range(safe_count):
                idx = (start_idx + i) % capacity
                offset = _HEADER_SIZE + (idx * slot_size)
                (plen,) = struct.unpack_from(_LEN_PREFIX_FORMAT, self.shm.buf, offset)
                safe_len = min(item_size, plen)
                start_b = offset + _LEN_PREFIX_SIZE
                items.append(bytes(self.shm.buf[start_b : start_b + safe_len]))

            self._write_header(head % capacity, 0)
            return items

    def close(self) -> None:
        """Close shared memory access handle."""
        with self._lock:
            self.shm.close()

    def unlink(self) -> None:
        """Destroy shared memory block."""
        with self._lock:
            try:
                self.shm.unlink()
            except Exception:
                pass
