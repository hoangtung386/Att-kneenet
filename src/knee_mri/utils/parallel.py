"""Song song hóa phần I/O + CPU (đọc DICOM, resize) để GPU không phải chờ.

Dùng luồng (không phải tiến trình): đọc file từ Google Drive bị chặn bởi độ trễ I/O
và numpy/pydicom nhả GIL ở phần nặng, nên luồng đủ nhanh mà không cần fork process
khi CUDA đã khởi tạo.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def prefetch_map(
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    workers: int,
    ahead: int | None = None,
) -> Iterator[R]:
    """Như ``map(fn, items)`` nhưng chạy ``fn`` song song, **giữ nguyên thứ tự**.

    Chỉ giữ tối đa ``ahead`` kết quả đang chờ trong bộ nhớ (mặc định ``4 * workers``).
    ``workers <= 1`` chạy tuần tự, không tạo luồng.
    """
    if workers <= 1:
        for item in items:
            yield fn(item)
        return

    limit = ahead if ahead is not None else workers * 4
    pending: deque[Future[R]] = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            for item in items:
                pending.append(pool.submit(fn, item))
                if len(pending) >= limit:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def unordered_map(
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    workers: int,
    ahead: int | None = None,
) -> Iterator[R]:
    """Như :func:`prefetch_map` nhưng trả kết quả **theo thứ tự hoàn thành**.

    Dùng khi thứ tự không quan trọng (dựng cache). Một lần đọc Drive bị kẹt chỉ chiếm
    đúng một luồng, thay vì chặn cả hàng đợi như bản giữ thứ tự (head-of-line blocking).
    """
    if workers <= 1:
        for item in items:
            yield fn(item)
        return

    limit = ahead if ahead is not None else workers * 4
    pending: set[Future[R]] = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            for item in items:
                pending.add(pool.submit(fn, item))
                while len(pending) >= limit:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        yield future.result()
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    yield future.result()
        finally:
            for future in pending:
                future.cancel()


def chunked(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    """Cắt ``items`` thành các đoạn liên tiếp dài tối đa ``size``."""
    size = max(1, size)
    for start in range(0, len(items), size):
        yield items[start : start + size]


__all__ = ["chunked", "prefetch_map", "unordered_map"]
