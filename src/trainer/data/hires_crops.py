# Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

"""Multi-scale virtual crops from native high-res (e.g. 48 MP) COLMAP photos at fixed GPU render size."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from trainer.data.colmap import (
    ColmapDataset,
    ColmapImageEntry,
    decode_colmap_image,
    read_colmap_image_bytes,
)
from trainer.data.dataset import Camera


def select_crop_scale(
    scales: tuple[float, ...],
    step: int,
    crop_from: int,
    total_iters: int,
    rng: np.random.Generator,
) -> float:
    """Pick the virtual-crop zoom scale with bounded 1x/high-res balance across finite or open-ended runs."""
    if len(scales) == 3:
        if total_iters > 0:
            span = max(1, total_iters - crop_from)
            progress = (step - crop_from) / float(span)
            if progress >= 0.85:
                probs = (0.75, 0.25, 0.00)
            elif progress >= 0.40:
                probs = (0.45, 0.35, 0.20)
            else:
                probs = (0.50, 0.35, 0.15)
        else:
            probs = (0.45, 0.35, 0.20)
        return float(rng.choice(scales, p=probs))
    if len(scales) == 2:
        if total_iters > 0:
            span = max(1, total_iters - crop_from)
            progress = (step - crop_from) / float(span)
            probs = (0.80, 0.20) if progress >= 0.85 else (0.60, 0.40)
        else:
            probs = (0.60, 0.40)
        return float(rng.choice(scales, p=probs))
    return float(rng.choice(scales))


def crop_camera(
    native_cam: Camera,
    x0: int,
    y0: int,
    cw: int,
    ch: int,
    out_w: int,
    out_h: int,
) -> Camera:
    """Build the pinhole Camera for a native-pixel crop [x0, x0+cw) x [y0, y0+ch) resized to (out_w, out_h)."""
    w0, h0 = native_cam.image_size
    m = native_cam.proj_matrix
    fx0 = 0.5 * float(m[0, 0]) * w0
    fy0 = 0.5 * float(m[1, 1]) * h0
    cx0 = 0.5 * (float(m[0, 2]) + 1.0) * w0
    cy0 = 0.5 * (float(m[1, 2]) + 1.0) * h0

    sx = float(out_w) / float(cw)
    sy = float(out_h) / float(ch)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = np.float32(2.0 * (fx0 * sx) / out_w)
    proj[1, 1] = np.float32(2.0 * (fy0 * sy) / out_h)
    proj[0, 2] = np.float32(2.0 * ((cx0 - float(x0)) * sx) / out_w - 1.0)
    proj[1, 2] = np.float32(2.0 * ((cy0 - float(y0)) * sy) / out_h - 1.0)
    proj[2, 2] = m[2, 2]
    proj[2, 3] = m[2, 3]
    proj[3, 2] = m[3, 2]
    return Camera(
        view_matrix=native_cam.view_matrix.copy(),
        proj_matrix=proj,
        image_size=(int(out_w), int(out_h)),
    )


class HiResCropProvider:
    """Thread-safe bounded LRU + async decode pool serving native-res multi-scale crops as RGBA uint8."""

    def __init__(
        self,
        dataset: ColmapDataset,
        out_width: int,
        out_height: int,
        cache_capacity: int = 4,
        workers: int = 2,
        load_alpha: bool = False,
    ) -> None:
        self._dataset = dataset
        self.out_width = int(out_width)
        self.out_height = int(out_height)
        self.capacity = max(1, int(cache_capacity))
        self._workers = max(1, int(workers))
        self._load_alpha = bool(load_alpha)
        self._lock = threading.Lock()
        self._cached: OrderedDict[int, np.ndarray] = OrderedDict()
        self._flight: dict[int, Future] = {}
        self._pinned: set[int] = set()
        self._pool: ThreadPoolExecutor | None = None
        self._closed = False

    def _image_dir(self, entry: ColmapImageEntry) -> Path:
        native_dir = getattr(self._dataset, "native_image_dir", None)
        if native_dir is not None and (native_dir / entry.image_name).is_file():
            return native_dir
        return self._dataset.image_dir

    def _decode_full(self, index: int) -> np.ndarray:
        entry = self._dataset.images[index]
        native_cam = entry.native_camera or entry.camera
        w0, h0 = native_cam.image_size
        img_dir = self._image_dir(entry)
        raw = read_colmap_image_bytes(entry, img_dir)
        return np.ascontiguousarray(
            decode_colmap_image(raw, entry.image_name, w0, h0, load_alpha=self._load_alpha))

    def _run_decode(self, index: int, future: Future) -> None:
        try:
            rgb = self._decode_full(index)
        except BaseException as exc:
            with self._lock:
                self._flight.pop(index, None)
            try:
                future.set_exception(exc)
            except InvalidStateError:
                pass
            return
        with self._lock:
            self._flight.pop(index, None)
            if self._closed:
                try:
                    future.set_exception(RuntimeError("HiResCropProvider closed"))
                except InvalidStateError:
                    pass
                return
            self._cached[index] = rgb
            self._cached.move_to_end(index)
            self._evict()
            try:
                future.set_result(rgb)
            except InvalidStateError:
                pass

    def _evict(self) -> None:
        unpinned = [i for i in self._cached if i not in self._pinned]
        over = len(self._cached) - self.capacity
        for idx in unpinned[:max(0, over)]:
            del self._cached[idx]

    def _get(self, index: int) -> np.ndarray:
        with self._lock:
            if self._closed:
                raise RuntimeError("HiResCropProvider is closed")
            arr = self._cached.get(index)
            if arr is not None:
                self._cached.move_to_end(index)
                return arr
            fut = self._flight.get(index)
            owner = fut is None
            if owner:
                fut = self._flight[index] = Future()
        if owner:
            self._run_decode(index, fut)
        return fut.result()

    def prefetch(self, indices: Sequence[int]) -> None:
        window = list(dict.fromkeys(int(i) for i in indices))
        with self._lock:
            if self._closed:
                return
            self._pinned = set(window)
            submit = []
            for idx in window:
                if idx in self._cached or idx in self._flight:
                    continue
                fut = self._flight[idx] = Future()
                submit.append((idx, fut))
            self._evict()
            if not submit:
                return
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self._workers, thread_name_prefix="hires-crop")
            for idx, fut in submit:
                self._pool.submit(self._run_decode, idx, fut)

    def sample_crop_with_uv(
        self,
        camera_index: int,
        scale: float,
        rng: np.random.Generator,
        center_bias: float = 0.5,
    ) -> tuple[Camera, np.ndarray, tuple[float, float, float, float]] | None:
        """Sample a crop at zoom factor ``scale`` and return ``(camera, rgba, crop_uv)``.

        ``crop_uv = (x0 / w0, y0 / h0, cw / w0, ch / h0)`` gives the normalized native-frame
        rectangle of the crop so auxiliary prior maps stay pixel-aligned.
        Returns ``None`` if the image does not have enough native resolution past ``out_width x out_height``.
        """
        import cv2

        entry = self._dataset.images[camera_index]
        native_cam = entry.native_camera or entry.camera
        w0, h0 = native_cam.image_size
        wr, hr = self.out_width, self.out_height
        eff_scale = min(float(scale), w0 / float(wr), h0 / float(hr))
        if eff_scale <= 1.01:
            return None

        cw = max(wr, min(w0, int(round(w0 / eff_scale))))
        ch = max(hr, min(h0, int(round(h0 / eff_scale))))
        mx = w0 - cw
        my = h0 - ch
        if mx <= 0:
            x0 = 0
        elif rng.random() < center_bias:
            x0 = int(np.clip(round(rng.normal(mx * 0.5, max(1.0, mx * 0.22))), 0, mx))
        else:
            x0 = int(rng.integers(0, mx + 1))

        if my <= 0:
            y0 = 0
        elif rng.random() < center_bias:
            y0 = int(np.clip(round(rng.normal(my * 0.5, max(1.0, my * 0.22))), 0, my))
        else:
            y0 = int(rng.integers(0, my + 1))

        img = self._get(camera_index)
        patch = img[y0:y0 + ch, x0:x0 + cw]
        if (cw, ch) != (wr, hr):
            patch = cv2.resize(patch, (wr, hr), interpolation=cv2.INTER_AREA)
        if patch.ndim == 3 and patch.shape[2] == 4:
            rgba = np.ascontiguousarray(patch)
        else:
            rgba = np.ascontiguousarray(cv2.cvtColor(patch, cv2.COLOR_RGB2RGBA))
        cam = crop_camera(native_cam, x0, y0, cw, ch, wr, hr)
        crop_uv = (x0 / float(w0), y0 / float(h0), cw / float(w0), ch / float(h0))
        return cam, rgba, crop_uv

    def sample_crop(
        self,
        camera_index: int,
        scale: float,
        rng: np.random.Generator,
        center_bias: float = 0.5,
    ) -> tuple[Camera, np.ndarray] | None:
        """Sample a crop at zoom factor ``scale`` for ``camera_index``.

        Returns ``None`` if the image does not have enough native resolution past ``out_width x out_height``.
        """
        sampled = self.sample_crop_with_uv(camera_index, scale, rng, center_bias)
        if sampled is None:
            return None
        return sampled[0], sampled[1]

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pool = self._pool
            self._pool = None
            flight = list(self._flight.values())
            self._flight.clear()
            self._cached.clear()
            self._pinned.clear()
        for fut in flight:
            try:
                fut.set_exception(RuntimeError("HiResCropProvider closed"))
            except InvalidStateError:
                pass
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
