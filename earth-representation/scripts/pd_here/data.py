"""Zero-commit read-only .pt reader and bit-exact lossless compact view cache for EO-30K."""

from __future__ import annotations

import io
import math
import mmap
import pickle
import struct
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from pd_here_stage68.data import Band, View
from pd_here_stage68.data import view as make_view
from pd_here_stage76.data_eo30k import ROOT as EO_ROOT
from pd_here_stage76.data_eo30k import Data as Stage76Data


class ReadOnlyPT:
    """Read PyTorch zip `.pt` archives via read-only `mmap.ACCESS_READ` (`0.00 GiB` Windows COW commit)."""

    DTYPE_MAP: ClassVar[dict] = {
        torch.IntStorage: np.int32,
        torch.ShortStorage: np.int16,
        torch.ByteStorage: np.uint8,
        torch.BoolStorage: np.bool_,
        torch.FloatStorage: np.float32,
        torch.HalfStorage: np.float16,
        torch.LongStorage: np.int64,
        torch.DoubleStorage: np.float64,
    }

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._f = self.path.open("rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        with zipfile.ZipFile(self._f, "r") as zf:
            prefix = zf.namelist()[0].split("/")[0]
            data_pkl = zf.read(f"{prefix}/data.pkl")
            offsets: dict[str, tuple[int, int]] = {}
            for info in zf.infolist():
                if "/data/" in info.filename:
                    if info.compress_type != zipfile.ZIP_STORED:
                        raise ValueError(f"Compressed .pt member unsupported: {info.filename}")
                    ho = info.header_offset
                    self._f.seek(ho + 26)
                    fn_len, ex_len = struct.unpack("<HH", self._f.read(4))
                    offsets[info.filename.split("/data/")[-1]] = (
                        ho + 30 + fn_len + ex_len,
                        info.file_size,
                    )

        dmap = self.DTYPE_MAP
        mm = self._mm

        def _rebuild_np(
            storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None
        ):
            arr = storage[storage_offset:]
            itemsize = arr.dtype.itemsize
            return np.lib.stride_tricks.as_strided(
                arr,
                shape=size,
                strides=tuple(s * itemsize for s in stride),
                writeable=False,
            )

        class _Unpickler(pickle.Unpickler):
            def persistent_load(u_self, saved_id):
                typename, storage_type, key, _loc, numel = saved_id
                if typename != "storage":
                    raise ValueError(f"Unexpected persistent_id: {typename}")
                off, _ = offsets[key]
                return np.frombuffer(mm, dtype=dmap[storage_type], count=numel, offset=off)

            def find_class(u_self, mod, name):
                if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_np
                return super().find_class(mod, name)

        self.data = _Unpickler(io.BytesIO(data_pkl)).load()

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_f", None) is not None:
            self._f.close()
            self._f = None


class CompactData(Stage76Data):
    """Bit-identical EO-30K loader avoiding Windows `torch.load(mmap=True)` commit bloat and 2x view RAM."""

    def __init__(self, cache_size: int | None = 20000):
        super().__init__()
        p = self.p
        orig_fetch = self.fetch
        self._ro_archives: list[ReadOnlyPT] = []

        @lru_cache(None)
        def ro_ws(k: str):
            reader = ReadOnlyPT(
                (EO_ROOT / "training-runs/pd_here/_temporal_s2_v1_cache") / (k + ".pt")
            )
            self._ro_archives.append(reader)
            return reader.data

        def fast_fetch(o):
            t, _i, *u = o["obs_id"].split(":")
            if t == "ws_s2":
                d = ro_ws(o["source_dataset"])
                j = int(u[0])
                return make_view(
                    d["x"][j].astype(np.float32) / 10000.0,
                    d["valid"][j],
                    tuple(map(Band, p.opt.spec[0])),
                    float(d["spacing_m"][j]),
                    10,
                    o["acq_date"],
                )
            return orig_fetch(o)

        self.fetch = fast_fetch
        self._compact_get = lru_cache(cache_size)(self._get_compact)
        # Override Stage76Data's instance-level `self.get` so all callers use the compact cache.
        self.get = self._unpack_get

    def _get_compact(self, i: str, variant: int = 0):
        v = self._get(i, variant)
        x = v.x
        xh = x.half()
        if torch.equal(xh.float(), x):
            xc, xmode = xh, 1
        else:
            xi = torch.round(x * 10000.0).clamp(-32768, 32767).to(torch.int16)
            if torch.equal(xi.float() / 10000.0, x):
                xc, xmode = xi, 2
            else:
                xc, xmode = x, 0
        q_np = v.q.numpy()
        shared = bool((q_np == q_np[0:1]).all())
        qb = np.packbits((q_np[0:1] if shared else q_np).reshape(-1))
        return (
            xc,
            xmode,
            qb,
            shared,
            tuple(v.q.shape),
            v.bands,
            v.pitch,
            v.native,
            v.date,
            v.offset,
            v.window,
            v.native_bands,
        )

    def _unpack_get(self, i: str, variant: int = 0) -> View:
        (
            xc,
            xmode,
            qb,
            shared,
            qshape,
            bands,
            pitch,
            native,
            date,
            offset,
            window,
            native_bands,
        ) = self._compact_get(i, variant)
        x = xc.float() if xmode == 1 else (xc.float() / 10000.0 if xmode == 2 else xc)
        if shared:
            q0 = (
                np.unpackbits(qb, count=qshape[1] * qshape[2])
                .reshape(1, qshape[1], qshape[2])
                .astype(bool)
            )
            q = torch.from_numpy(q0).expand(qshape).contiguous()
        else:
            q = torch.from_numpy(
                np.unpackbits(qb, count=math.prod(qshape)).reshape(qshape).astype(bool)
            )
        return View(x, q, bands, pitch, native, date, offset, window, native_bands)

    def cache_info(self):
        return self._compact_get.cache_info()


__all__ = ["CompactData", "ReadOnlyPT"]
