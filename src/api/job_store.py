from collections import OrderedDict
import time
import threading
from typing import Optional, Tuple
from src.schemas.ocr import OCRJobResult

class InMemoryJobStore:
    """
    In-memory job store for OCR results.
    Used to track the status and final output of asynchronous background jobs.
    In a production environment, this should be replaced with a persistent store like Redis.
    Includes time-to-live (TTL) eviction and LRU eviction in amortized O(1) using OrderedDict.
    """
    def __init__(self, max_size: int = 1000, ttl_seconds: float = 3600.0):
        self._entries: "OrderedDict[str, Tuple[OCRJobResult, float]]" = OrderedDict()
        self._lock = threading.Lock()
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds

    def _evict_expired(self, now: float):
        """Removes expired jobs from the head of the LRU OrderedDict in O(k) time. Must be called under lock."""
        while self._entries:
            _, (_, ts) = next(iter(self._entries.items()))
            if now - ts > self._ttl_seconds:
                self._entries.popitem(last=False)
            else:
                break

    def _evict_lru(self):
        """Removes the oldest (least recently accessed) job in O(1). Must be called under lock."""
        if self._entries:
            self._entries.popitem(last=False)

    def get(self, job_id: str) -> Optional[OCRJobResult]:
        """Retrieves a job result by its ID and updates its access time."""
        with self._lock:
            now = time.time()
            self._evict_expired(now)
            entry = self._entries.get(job_id)
            if entry is not None:
                result, _ = entry
                self._entries[job_id] = (result, now)
                self._entries.move_to_end(job_id)
                return result
            return None

    def set(self, job_id: str, result: OCRJobResult):
        """Stores or updates a job result, evicting expired or LRU items if full."""
        with self._lock:
            now = time.time()
            self._evict_expired(now)

            # If still over limit and adding a new key would exceed max_size
            if len(self._entries) >= self._max_size and job_id not in self._entries:
                self._evict_lru()

            self._entries[job_id] = (result, now)
            self._entries.move_to_end(job_id)

    def exists(self, job_id: str) -> bool:
        """Checks if a job with the given ID exists."""
        with self._lock:
            now = time.time()
            self._evict_expired(now)
            return job_id in self._entries
