import cv2
import numpy as np
import zlib
import pickle
import time
import os
import argparse
import json
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.fftpack import dct as _sp_dct, idct as _sp_idct
import pywt
try:
    from skimage.metrics import structural_similarity as skimage_ssim
    SKIMAGE_OK = True
except Exception:
    SKIMAGE_OK = False
    skimage_ssim = None
CUPY_OK = False
NUMBA_OK = False
cp = None
_CP_DCT = None
CPU_COUNT = max(1, os.cpu_count() or 1)

def _detect_acceleration() -> None:
    global CUPY_OK, NUMBA_OK, cp, _CP_DCT
    try:
        import cupy as _cp
        if _cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError('Brak urządzeń CUDA')
        cp = _cp
        CUPY_OK = True
        try:
            from cupyx.scipy.fft import dct as _cd, idct as _ci
            _CP_DCT = (_cd, _ci)
        except ImportError:
            try:
                from cupyx.scipy.fftpack import dct as _cd, idct as _ci
                _CP_DCT = (_cd, _ci)
            except ImportError:
                pass
    except Exception:
        pass
    try:
        import numba
        NUMBA_OK = True
    except Exception:
        pass
_detect_acceleration()
CUDA_DIAMOND_OK = False
try:
    from numba import cuda
    try:
        import warnings as _warnings
        from numba.core.errors import NumbaPerformanceWarning as _NbPerfWarn
        _warnings.filterwarnings('ignore', category=_NbPerfWarn)
    except Exception:
        pass

    @cuda.jit
    def _cuda_test_kernel(a):
        i = cuda.grid(1)
        if i < a.size:
            a[i] += 1
    _test = np.zeros(1, dtype=np.int32)
    _d_test = cuda.to_device(_test)
    _cuda_test_kernel[1, 1](_d_test)
    cuda.synchronize()
    CUDA_DIAMOND_OK = True
except Exception:
    CUDA_DIAMOND_OK = False
if NUMBA_OK:
    from numba import njit, prange

    @njit(parallel=True, cache=True, fastmath=True, nogil=True)
    def _numba_diamond_parallel(cur: np.ndarray, ref: np.ndarray, nby: int, nbx: int, bh: int, bw: int, sr: int) -> np.ndarray:
        rh, rw = ref.shape
        mvs = np.zeros((nby, nbx, 2), dtype=np.int32)
        LD_dy = (-2, -1, -1, 0, 0, 1, 1, 2)
        LD_dx = (0, -1, 1, -2, 2, -1, 1, 0)
        SD_dy = (-1, 0, 0, 0, 1)
        SD_dx = (0, -1, 0, 1, 0)
        for iby in prange(nby):
            for ibx in range(nbx):
                by = iby * bh
                bx = ibx * bw
                best_sad = np.float32(0.0)
                for py in range(bh):
                    for px in range(bw):
                        best_sad += np.abs(np.float32(cur[by + py, bx + px]) - np.float32(ref[by + py, bx + px]))
                best_dy = np.int32(0)
                best_dx = np.int32(0)
                changed = True
                while changed:
                    changed = False
                    for k in range(8):
                        ny = best_dy + LD_dy[k]
                        nx = best_dx + LD_dx[k]
                        if ny < -sr or ny > sr or nx < -sr or (nx > sr):
                            continue
                        ry = by + ny
                        rx = bx + nx
                        if ry < 0 or ry + bh > rh or rx < 0 or (rx + bw > rw):
                            continue
                        s = np.float32(0.0)
                        for py in range(bh):
                            for px in range(bw):
                                s += np.abs(np.float32(cur[by + py, bx + px]) - np.float32(ref[ry + py, rx + px]))
                        if s < best_sad:
                            best_sad = s
                            best_dy = np.int32(ny)
                            best_dx = np.int32(nx)
                            changed = True
                for k in range(5):
                    ny = best_dy + SD_dy[k]
                    nx = best_dx + SD_dx[k]
                    if ny < -sr or ny > sr or nx < -sr or (nx > sr):
                        continue
                    ry = by + ny
                    rx = bx + nx
                    if ry < 0 or ry + bh > rh or rx < 0 or (rx + bw > rw):
                        continue
                    s = np.float32(0.0)
                    for py in range(bh):
                        for px in range(bw):
                            s += np.abs(np.float32(cur[by + py, bx + px]) - np.float32(ref[ry + py, rx + px]))
                    if s < best_sad:
                        best_sad = s
                        best_dy = np.int32(ny)
                        best_dx = np.int32(nx)
                mvs[iby, ibx, 0] = best_dy
                mvs[iby, ibx, 1] = best_dx
        return mvs
    _dummy = np.ones((16, 16), dtype=np.float32)
    _numba_diamond_parallel(_dummy, _dummy, 1, 1, 16, 16, 4)

@dataclass
class CodecConfig:
    block_size: int = 64
    search_range: int = 4
    pyramid_levels: int = 3
    quant_step: int = 20
    filter_mode: str = 'none'
    pyramid_mode: str = 'classical'
    chroma_mode: str = '420'
    accel_mode: str = 'none'
    input_path: str = ''
    output_path: str = 'output.bin'
    max_frames: Optional[int] = None

def rgb_to_ycbcr(frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = frame_bgr.astype(np.float32)
    Y = 0.299 * f[:, :, 2] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 0]
    Cb = -0.16874 * f[:, :, 2] - 0.33126 * f[:, :, 1] + 0.5 * f[:, :, 0] + 128.0
    Cr = 0.5 * f[:, :, 2] - 0.41869 * f[:, :, 1] - 0.08131 * f[:, :, 0] + 128.0
    return (Y, Cb, Cr)

def ycbcr_to_bgr(Y: np.ndarray, Cb: np.ndarray, Cr: np.ndarray) -> np.ndarray:
    h, w = Y.shape
    Cb_up = cv2.resize(Cb, (w, h), interpolation=cv2.INTER_LINEAR)
    Cr_up = cv2.resize(Cr, (w, h), interpolation=cv2.INTER_LINEAR)
    R = Y + 1.402 * (Cr_up - 128.0)
    G = Y - 0.34414 * (Cb_up - 128.0) - 0.71414 * (Cr_up - 128.0)
    B = Y + 1.772 * (Cb_up - 128.0)
    return np.clip(np.stack([B, G, R], axis=2), 0, 255).astype(np.uint8)

def subsample_chroma(Cb, Cr, mode):
    h, w = Cb.shape
    if mode == '420':
        return (cv2.resize(Cb, (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.resize(Cr, (w // 2, h // 2), interpolation=cv2.INTER_AREA))
    if mode == '422':
        return (cv2.resize(Cb, (w // 2, h), interpolation=cv2.INTER_AREA), cv2.resize(Cr, (w // 2, h), interpolation=cv2.INTER_AREA))
    return (Cb.copy(), Cr.copy())

def _chroma_shape(height: int, width: int, mode: str) -> Tuple[int, int]:
    if mode == '420':
        return (height // 2, width // 2)
    if mode == '422':
        return (height, width // 2)
    return (height, width)

def apply_prefilter(Y: np.ndarray, mode: str) -> np.ndarray:
    if mode == 'gaussian':
        return cv2.GaussianBlur(Y, (5, 5), 1.0)
    if mode == 'wavelet':
        cA, (cH, cV, cD) = pywt.dwt2(Y, 'haar')
        thr = 5.0
        cH = pywt.threshold(cH, thr, mode='soft')
        cV = pywt.threshold(cV, thr, mode='soft')
        cD = pywt.threshold(cD, thr, mode='soft')
        return pywt.idwt2((cA, (cH, cV, cD)), 'haar').astype(np.float32)
    return Y.copy()

def build_pyramid(img: np.ndarray, levels: int, mode: str) -> List[np.ndarray]:
    pyr = [img.astype(np.float32)]
    cur = pyr[0]
    for _ in range(levels - 1):
        if mode == 'mra':
            cA, _ = pywt.dwt2(cur, 'haar')
            cur = cA.astype(np.float32)
        else:
            blurred = cv2.GaussianBlur(cur, (5, 5), 1.0)
            cur = cv2.resize(blurred, (blurred.shape[1] // 2, blurred.shape[0] // 2), interpolation=cv2.INTER_AREA)
        pyr.append(cur)
    return list(reversed(pyr))
_LD = [(-2, 0), (-1, -1), (-1, 1), (0, -2), (0, 2), (1, -1), (1, 1), (2, 0)]
_SD = [(-1, 0), (0, -1), (0, 0), (0, 1), (1, 0)]

def _sad_np(block: np.ndarray, ref: np.ndarray, ry: int, rx: int, bh: int, bw: int) -> float:
    rh, rw = ref.shape
    if ry < 0 or rx < 0 or ry + bh > rh or (rx + bw > rw):
        return float('inf')
    return float(np.sum(np.abs(block - ref[ry:ry + bh, rx:rx + bw])))

def _diamond_one_block(cur, ref, by, bx, bh, bw, sr):
    block = cur[by:by + bh, bx:bx + bw]
    best_sad = _sad_np(block, ref, by, bx, bh, bw)
    bdy, bdx = (0, 0)
    changed = True
    while changed:
        changed = False
        for dy, dx in _LD:
            ny, nx = (bdy + dy, bdx + dx)
            if abs(ny) > sr or abs(nx) > sr:
                continue
            s = _sad_np(block, ref, by + ny, bx + nx, bh, bw)
            if s < best_sad:
                best_sad, bdy, bdx, changed = (s, ny, nx, True)
    for dy, dx in _SD:
        ny, nx = (bdy + dy, bdx + dx)
        if abs(ny) > sr or abs(nx) > sr:
            continue
        s = _sad_np(block, ref, by + ny, bx + nx, bh, bw)
        if s < best_sad:
            best_sad, bdy, bdx = (s, ny, nx)
    return (bdy, bdx)

def _me_sequential(cur, ref, nby, nbx, bh, bw, sr):
    mvs = np.zeros((nby, nbx, 2), dtype=np.int32)
    for iby in range(nby):
        for ibx in range(nbx):
            dy, dx = _diamond_one_block(cur, ref, iby * bh, ibx * bw, bh, bw, sr)
            mvs[iby, ibx] = [dy, dx]
    return mvs

def _me_cpu_parallel(cur: np.ndarray, ref: np.ndarray, nby: int, nbx: int, bh: int, bw: int, sr: int) -> np.ndarray:
    if NUMBA_OK:
        return _numba_diamond_parallel(cur.astype(np.float32), ref.astype(np.float32), nby, nbx, bh, bw, sr)
    else:
        mvs = np.zeros((nby, nbx, 2), dtype=np.int32)

        def _row(iby):
            row = np.zeros((nbx, 2), dtype=np.int32)
            for ibx in range(nbx):
                dy, dx = _diamond_one_block(cur, ref, iby * bh, ibx * bw, bh, bw, sr)
                row[ibx] = [dy, dx]
            return (iby, row)
        with ThreadPoolExecutor(max_workers=CPU_COUNT) as ex:
            futures = {ex.submit(_row, iby): iby for iby in range(nby)}
            for f in as_completed(futures):
                iby, row = f.result()
                mvs[iby] = row
        return mvs

def _me_gpu_vectorized(cur: np.ndarray, ref: np.ndarray, nby: int, nbx: int, bh: int, bw: int, sr: int) -> np.ndarray:
    if not CUPY_OK:
        return _me_sequential(cur, ref, nby, nbx, bh, bw, sr)
    rh, rw = cur.shape
    cur_cp = cp.asarray(cur, dtype=cp.float32)
    ref_cp = cp.asarray(ref, dtype=cp.float32)
    ref_pad = cp.pad(ref_cp, sr, mode='edge')
    try:
        from cupy.lib.stride_tricks import sliding_window_view as _cp_swv
        cur_wins = _cp_swv(cur_cp, (bh, bw))
        cur_blocks = cp.ascontiguousarray(cur_wins[0:nby * bh:bh, 0:nbx * bw:bw])
        ref_wins = _cp_swv(ref_pad, (bh, bw))
        _use_swv = True
    except (ImportError, AttributeError):
        cur_blocks = cp.stack([cp.stack([cur_cp[iby * bh:(iby + 1) * bh, ibx * bw:(ibx + 1) * bw] for ibx in range(nbx)]) for iby in range(nby)])
        ref_wins = None
        _use_swv = False
    best_sad = cp.full((nby, nbx), cp.inf, dtype=cp.float32)
    best_mv = cp.zeros((nby, nbx, 2), dtype=cp.int32)
    for dy in range(-sr, sr + 1):
        for dx in range(-sr, sr + 1):
            if _use_swv:
                y0 = sr + dy
                x0 = sr + dx
                ref_shifted = ref_wins[y0:y0 + nby * bh:bh, x0:x0 + nbx * bw:bw][:nby, :nbx]
            else:
                ref_shifted = cp.zeros((nby, nbx, bh, bw), dtype=cp.float32)
                for iby in range(nby):
                    for ibx in range(nbx):
                        ry = iby * bh + dy
                        rx = ibx * bw + dx
                        if 0 <= ry and ry + bh <= rh and (0 <= rx) and (rx + bw <= rw):
                            ref_shifted[iby, ibx] = ref_cp[ry:ry + bh, rx:rx + bw]
                        else:
                            ref_shifted[iby, ibx] = cp.inf
            sads = cp.sum(cp.abs(cur_blocks - ref_shifted), axis=(2, 3)).astype(cp.float32)
            improved = sads < best_sad
            best_sad = cp.where(improved, sads, best_sad)
            best_mv[:, :, 0] = cp.where(improved, dy, best_mv[:, :, 0])
            best_mv[:, :, 1] = cp.where(improved, dx, best_mv[:, :, 1])
    return cp.asnumpy(best_mv)
if CUDA_DIAMOND_OK:

    @cuda.jit(device=True)
    def _cuda_sad(cur, ref, by, bx, ry, rx, bh, bw):
        h = ref.shape[0]
        w = ref.shape[1]
        if ry < 0 or rx < 0 or ry + bh > h or (rx + bw > w):
            return 1e+30
        s = 0.0
        for py in range(bh):
            for px in range(bw):
                a = cur[by + py, bx + px]
                b = ref[ry + py, rx + px]
                d = a - b
                if d < 0:
                    d = -d
                s += d
        return s

    @cuda.jit
    def _cuda_diamond_kernel(cur, ref, mvs, nby, nbx, bh, bw, sr, max_iters):
        tid = cuda.grid(1)
        total = nby * nbx
        if tid >= total:
            return
        iby = tid // nbx
        ibx = tid - iby * nbx
        by = iby * bh
        bx = ibx * bw
        best_dy = 0
        best_dx = 0
        best_sad = _cuda_sad(cur, ref, by, bx, by, bx, bh, bw)
        for _pass in range(max_iters):
            for k in range(8):
                ddy = 0
                ddx = 0
                if k == 0:
                    ddy = -2
                    ddx = 0
                elif k == 1:
                    ddy = -1
                    ddx = -1
                elif k == 2:
                    ddy = -1
                    ddx = 1
                elif k == 3:
                    ddy = 0
                    ddx = -2
                elif k == 4:
                    ddy = 0
                    ddx = 2
                elif k == 5:
                    ddy = 1
                    ddx = -1
                elif k == 6:
                    ddy = 1
                    ddx = 1
                else:
                    ddy = 2
                    ddx = 0
                ndy = best_dy + ddy
                ndx = best_dx + ddx
                if ndy < -sr or ndy > sr or ndx < -sr or (ndx > sr):
                    continue
                ry = by + ndy
                rx = bx + ndx
                s = _cuda_sad(cur, ref, by, bx, ry, rx, bh, bw)
                if s < best_sad:
                    best_sad = s
                    best_dy = ndy
                    best_dx = ndx
        for k in range(5):
            ddy = 0
            ddx = 0
            if k == 0:
                ddy = -1
                ddx = 0
            elif k == 1:
                ddy = 0
                ddx = -1
            elif k == 2:
                ddy = 0
                ddx = 0
            elif k == 3:
                ddy = 0
                ddx = 1
            else:
                ddy = 1
                ddx = 0
            ndy = best_dy + ddy
            ndx = best_dx + ddx
            if ndy < -sr or ndy > sr or ndx < -sr or (ndx > sr):
                continue
            ry = by + ndy
            rx = bx + ndx
            s = _cuda_sad(cur, ref, by, bx, ry, rx, bh, bw)
            if s < best_sad:
                best_sad = s
                best_dy = ndy
                best_dx = ndx
        mvs[iby, ibx, 0] = best_dy
        mvs[iby, ibx, 1] = best_dx

def _me_gpu_diamond(cur: np.ndarray, ref: np.ndarray, nby: int, nbx: int, bh: int, bw: int, sr: int) -> np.ndarray:
    if not CUDA_DIAMOND_OK:
        return _me_sequential(cur, ref, nby, nbx, bh, bw, sr)
    cur32 = np.ascontiguousarray(cur.astype(np.float32))
    ref32 = np.ascontiguousarray(ref.astype(np.float32))
    d_cur = cuda.to_device(cur32)
    d_ref = cuda.to_device(ref32)
    d_mvs = cuda.device_array((nby, nbx, 2), dtype=np.int32)
    threads = 128
    blocks = (nby * nbx + threads - 1) // threads
    max_iters = 2 * sr + 4
    _cuda_diamond_kernel[blocks, threads](d_cur, d_ref, d_mvs, nby, nbx, bh, bw, sr, max_iters)
    cuda.synchronize()
    return d_mvs.copy_to_host()

def _upsample_mvs(mvs: np.ndarray, nby: int, nbx: int) -> np.ndarray:
    old_nby, old_nbx = mvs.shape[:2]
    src_y = np.minimum(np.arange(nby) * old_nby // nby, old_nby - 1)
    src_x = np.minimum(np.arange(nbx) * old_nbx // nbx, old_nbx - 1)
    return mvs[src_y][:, src_x].astype(np.int32)

def estimate_motion_on_pyramid(cur: np.ndarray, ref: np.ndarray, cfg: CodecConfig) -> np.ndarray:
    pyr_cur = build_pyramid(cur, cfg.pyramid_levels, cfg.pyramid_mode)
    pyr_ref = build_pyramid(ref, cfg.pyramid_levels, cfg.pyramid_mode)
    mvs_prev: Optional[np.ndarray] = None
    for level, (c_img, r_img) in enumerate(zip(pyr_cur, pyr_ref)):
        scale = 2 ** (cfg.pyramid_levels - 1 - level)
        bsize = max(4, cfg.block_size // scale)
        sr = max(4, cfg.search_range // max(1, scale // 2))
        h, w = c_img.shape
        nby = max(1, h // bsize)
        nbx = max(1, w // bsize)
        if mvs_prev is not None:
            pred_mvs = _upsample_mvs(mvs_prev, nby, nbx) * 2
            ref_for_search = motion_compensate(r_img.astype(np.float32), pred_mvs, cfg.accel_mode)
        else:
            pred_mvs = np.zeros((nby, nbx, 2), dtype=np.int32)
            ref_for_search = r_img
        if cfg.accel_mode == 'gpu' and CUDA_DIAMOND_OK:
            delta_mvs = _me_gpu_diamond(c_img.astype(np.float32), ref_for_search.astype(np.float32), nby, nbx, bsize, bsize, sr)
        elif cfg.accel_mode == 'gpu' and CUPY_OK:
            delta_mvs = _me_gpu_vectorized(c_img.astype(np.float32), ref_for_search.astype(np.float32), nby, nbx, bsize, bsize, sr)
        elif cfg.accel_mode == 'cpu':
            delta_mvs = _me_cpu_parallel(c_img.astype(np.float32), ref_for_search.astype(np.float32), nby, nbx, bsize, bsize, sr)
        else:
            delta_mvs = _me_sequential(c_img.astype(np.float32), ref_for_search.astype(np.float32), nby, nbx, bsize, bsize, sr)
        mvs_prev = pred_mvs + delta_mvs.astype(np.int32)
    return mvs_prev

def motion_compensate(ref: np.ndarray, mvs: np.ndarray, accel: str='none') -> np.ndarray:
    h, w = ref.shape
    nby, nbx = mvs.shape[:2]
    bh = h // nby
    bw = w // nbx
    hc, wc = (nby * bh, nbx * bw)
    if accel == 'gpu' and CUPY_OK:
        ref_cp = cp.asarray(ref, dtype=cp.float32)
        dy = cp.asarray(mvs[:, :, 0].astype(np.int32))
        dx = cp.asarray(mvs[:, :, 1].astype(np.int32))
        iby_idx = cp.arange(nby).reshape(-1, 1)
        ibx_idx = cp.arange(nbx).reshape(1, -1)
        ry0 = cp.clip(iby_idx * bh + dy, 0, h - bh)
        rx0 = cp.clip(ibx_idx * bw + dx, 0, w - bw)
        y_idx = cp.arange(hc)
        x_idx = cp.arange(wc)
        iby_of_y = y_idx // bh
        row_in_y = y_idx - iby_of_y * bh
        ibx_of_x = x_idx // bw
        col_in_x = x_idx - ibx_of_x * bw
        src_row = ry0[iby_of_y][:, ibx_of_x] + row_in_y[:, None]
        src_col = rx0[iby_of_y][:, ibx_of_x] + col_in_x[None, :]
        pred_cp = ref_cp.copy()
        pred_cp[:hc, :wc] = ref_cp[src_row, src_col]
        return cp.asnumpy(pred_cp)
    pred = ref.copy()
    for iby in range(nby):
        for ibx in range(nbx):
            dy_ = int(mvs[iby, ibx, 0])
            dx_ = int(mvs[iby, ibx, 1])
            by = iby * bh
            bx = ibx * bw
            ry = int(np.clip(by + dy_, 0, h - bh))
            rx = int(np.clip(bx + dx_, 0, w - bw))
            pred[by:by + bh, bx:bx + bw] = ref[ry:ry + bh, rx:rx + bw]
    return pred

def _dct2_cpu(block):
    return _sp_dct(_sp_dct(block.T, norm='ortho').T, norm='ortho')

def _idct2_cpu(block):
    return _sp_idct(_sp_idct(block.T, norm='ortho').T, norm='ortho')

def quantize_residual(residual: np.ndarray, quant_step: int, accel: str='none', dct_bs: int=8) -> np.ndarray:
    h, w = residual.shape
    pad_h = -h % dct_bs
    pad_w = -w % dct_bs
    if pad_h or pad_w:
        residual = np.pad(residual, ((0, pad_h), (0, pad_w)), mode='edge')
    hp, wp = residual.shape
    nby, nbx = (hp // dct_bs, wp // dct_bs)
    if accel != 'none':
        blocks = residual.reshape(nby, dct_bs, nbx, dct_bs).transpose(0, 2, 1, 3)
        flat = blocks.reshape(-1, dct_bs, dct_bs)
        if accel == 'gpu' and CUPY_OK and (_CP_DCT is not None):
            flat_cp = cp.asarray(flat, dtype=cp.float32)
            c1 = _CP_DCT[0](flat_cp, axis=1, norm='ortho', type=2)
            c2 = _CP_DCT[0](c1, axis=2, norm='ortho', type=2)
            q_flat = cp.round(c2 / quant_step).astype(cp.int16)
            q_flat = cp.asnumpy(q_flat)
        else:
            c1 = _sp_dct(flat, axis=1, norm='ortho', type=2)
            c2 = _sp_dct(c1, axis=2, norm='ortho', type=2)
            q_flat = np.round(c2 / quant_step).astype(np.int16)
        q_blocks = q_flat.reshape(nby, nbx, dct_bs, dct_bs)
        coeffs = q_blocks.transpose(0, 2, 1, 3).reshape(hp, wp)
        return coeffs
    coeffs = np.zeros((hp, wp), dtype=np.int16)
    for by in range(0, hp, dct_bs):
        for bx in range(0, wp, dct_bs):
            c = _dct2_cpu(residual[by:by + dct_bs, bx:bx + dct_bs])
            coeffs[by:by + dct_bs, bx:bx + dct_bs] = np.round(c / quant_step).astype(np.int16)
    return coeffs

def dequantize_residual(coeffs: np.ndarray, quant_step: int, accel: str='none', dct_bs: int=8, out_shape: Optional[Tuple[int, int]]=None) -> np.ndarray:
    h, w = coeffs.shape
    nby, nbx = (h // dct_bs, w // dct_bs)
    if accel != 'none':
        flat_int = coeffs.reshape(nby, dct_bs, nbx, dct_bs).transpose(0, 2, 1, 3)
        flat = flat_int.reshape(-1, dct_bs, dct_bs).astype(np.float32) * quant_step
        if accel == 'gpu' and CUPY_OK and (_CP_DCT is not None):
            flat_cp = cp.asarray(flat)
            i1 = _CP_DCT[1](flat_cp, axis=1, norm='ortho', type=2)
            i2 = _CP_DCT[1](i1, axis=2, norm='ortho', type=2)
            rec = cp.asnumpy(i2)
        else:
            i1 = _sp_idct(flat, axis=1, norm='ortho', type=2)
            rec = _sp_idct(i1, axis=2, norm='ortho', type=2)
        q_blocks = rec.reshape(nby, nbx, dct_bs, dct_bs)
        residual = q_blocks.transpose(0, 2, 1, 3).reshape(h, w)
    else:
        residual = np.zeros((h, w), dtype=np.float32)
        for by in range(0, h, dct_bs):
            for bx in range(0, w, dct_bs):
                c = coeffs[by:by + dct_bs, bx:bx + dct_bs].astype(np.float32) * quant_step
                residual[by:by + dct_bs, bx:bx + dct_bs] = _idct2_cpu(c)
    if out_shape is not None and (residual.shape[0] != out_shape[0] or residual.shape[1] != out_shape[1]):
        residual = residual[:out_shape[0], :out_shape[1]]
    return residual

class Encoder:

    def __init__(self, cfg: CodecConfig):
        self.cfg = cfg
        self.stats: dict = {}

    def encode(self) -> bytes:
        cfg = self.cfg
        cap = cv2.VideoCapture(cfg.input_path)
        if not cap.isOpened():
            raise RuntimeError(f'Nie można otworzyć: {cfg.input_path}')
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        header = {'fps': fps, 'width': width, 'height': height, 'config': cfg.__dict__}
        frames_out: List[bytes] = []
        Y_ref: Optional[np.ndarray] = None
        frame_idx = 0
        t0 = time.perf_counter()
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            if cfg.max_frames is not None and frame_idx >= cfg.max_frames:
                break
            Y, Cb, Cr = rgb_to_ycbcr(bgr)
            Cb_s, Cr_s = subsample_chroma(Cb, Cr, cfg.chroma_mode)
            Cb_q = quantize_residual(Cb_s.astype(np.float32) - 128.0, cfg.quant_step, cfg.accel_mode)
            Cr_q = quantize_residual(Cr_s.astype(np.float32) - 128.0, cfg.quant_step, cfg.accel_mode)
            if frame_idx == 0:
                Y_q = quantize_residual(Y.astype(np.float32) - 128.0, cfg.quant_step, cfg.accel_mode)
                fdata = {'type': 'I', 'Y_q': Y_q, 'Cb_q': Cb_q, 'Cr_q': Cr_q}
                Y_rec = dequantize_residual(Y_q, cfg.quant_step, cfg.accel_mode, out_shape=Y.shape) + 128.0
                Y_ref = np.clip(Y_rec, 0, 255).astype(np.float32)
            else:
                Y_f = apply_prefilter(Y, cfg.filter_mode)
                Yf_r = apply_prefilter(Y_ref, cfg.filter_mode)
                mvs = estimate_motion_on_pyramid(Y_f, Yf_r, cfg)
                Y_pred = motion_compensate(Y_ref, mvs, cfg.accel_mode)
                R = Y.astype(np.float32) - Y_pred.astype(np.float32)
                R_q = quantize_residual(R, cfg.quant_step, cfg.accel_mode)
                R_rec = dequantize_residual(R_q, cfg.quant_step, cfg.accel_mode, out_shape=Y_pred.shape)
                Y_ref = np.clip(Y_pred + R_rec, 0, 255).astype(np.float32)
                fdata = {'type': 'P', 'mvs': mvs.astype(np.int16), 'R_q': R_q, 'Cb_q': Cb_q, 'Cr_q': Cr_q}
            compressed = zlib.compress(pickle.dumps(fdata, protocol=4), level=6)
            frames_out.append(compressed)
            frame_idx += 1
        cap.release()
        elapsed = time.perf_counter() - t0
        self.stats = {'encode_time_s': round(elapsed, 3), 'total_frames': frame_idx, 'fps_enc': round(frame_idx / elapsed, 2) if elapsed > 0 else 0}
        stream = pickle.dumps({'header': header, 'frames': frames_out}, protocol=4)
        return stream

class Decoder:

    def __init__(self):
        self.stats: dict = {}

    def decode(self, stream: bytes) -> List[np.ndarray]:
        data = pickle.loads(stream)
        header = data['header']
        cfg = CodecConfig(**header['config'])
        frames_comp: List[bytes] = data['frames']
        height = header['height']
        width = header['width']
        ch, cw = _chroma_shape(height, width, cfg.chroma_mode)
        frames_bgr: List[np.ndarray] = []
        Y_ref: Optional[np.ndarray] = None
        t0 = time.perf_counter()
        for idx, comp in enumerate(frames_comp):
            fdata = pickle.loads(zlib.decompress(comp))
            Cb_s = np.clip(dequantize_residual(fdata['Cb_q'], cfg.quant_step, cfg.accel_mode, out_shape=(ch, cw)) + 128.0, 0, 255).astype(np.float32)
            Cr_s = np.clip(dequantize_residual(fdata['Cr_q'], cfg.quant_step, cfg.accel_mode, out_shape=(ch, cw)) + 128.0, 0, 255).astype(np.float32)
            if fdata['type'] == 'I':
                Y_rec = dequantize_residual(fdata['Y_q'], cfg.quant_step, cfg.accel_mode, out_shape=(height, width)) + 128.0
                Y = np.clip(Y_rec, 0, 255).astype(np.float32)
                Y_ref = Y.copy()
            else:
                mvs = fdata['mvs'].astype(np.int32)
                R_q = fdata['R_q']
                Y_pred = motion_compensate(Y_ref, mvs, cfg.accel_mode)
                R_rec = dequantize_residual(R_q, cfg.quant_step, cfg.accel_mode, out_shape=Y_pred.shape)
                Y = np.clip(Y_pred + R_rec, 0, 255).astype(np.float32)
                Y_ref = Y.copy()
            frames_bgr.append(ycbcr_to_bgr(Y, Cb_s, Cr_s))
        elapsed = time.perf_counter() - t0
        self.stats = {'decode_time_s': round(elapsed, 3), 'total_frames': len(frames_bgr), 'fps_dec': round(len(frames_bgr) / elapsed, 2) if elapsed > 0 else 0}
        return frames_bgr

def frame_to_y(frame_bgr: np.ndarray) -> np.ndarray:
    Y, _, _ = rgb_to_ycbcr(frame_bgr)
    return np.clip(Y, 0, 255).astype(np.float32)

def mse_y(orig: np.ndarray, rec: np.ndarray) -> float:
    Yo = frame_to_y(orig)
    Yr = frame_to_y(rec)
    return float(np.mean((Yo - Yr) ** 2))

def psnr_y(orig: np.ndarray, rec: np.ndarray) -> float:
    mse = mse_y(orig, rec)
    return float('inf') if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)

def ssim_y(orig: np.ndarray, rec: np.ndarray) -> float:
    if not SKIMAGE_OK:
        return float('nan')
    Yo = frame_to_y(orig)
    Yr = frame_to_y(rec)
    return float(skimage_ssim(Yo, Yr, data_range=255.0))

def ms_ssim_y(orig: np.ndarray, rec: np.ndarray, levels: int=5) -> float:
    if not SKIMAGE_OK:
        return float('nan')
    weights = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333], dtype=np.float32)
    Yo = frame_to_y(orig)
    Yr = frame_to_y(rec)
    vals = []
    for level in range(levels):
        if Yo.shape[0] < 32 or Yo.shape[1] < 32:
            break
        val = skimage_ssim(Yo, Yr, data_range=255.0)
        vals.append(max(float(val), 1e-06))
        Yo = cv2.resize(Yo, (Yo.shape[1] // 2, Yo.shape[0] // 2), interpolation=cv2.INTER_AREA)
        Yr = cv2.resize(Yr, (Yr.shape[1] // 2, Yr.shape[0] // 2), interpolation=cv2.INTER_AREA)
    if not vals:
        return float('nan')
    w = weights[:len(vals)]
    w = w / np.sum(w)
    vals = np.array(vals, dtype=np.float32)
    return float(np.prod(vals ** w))

def compute_metrics(originals: List[np.ndarray], decoded: List[np.ndarray]) -> dict:
    psnr_vals = []
    ssim_vals = []
    ms_ssim_vals = []
    for o, d in zip(originals, decoded):
        d_r = cv2.resize(d, (o.shape[1], o.shape[0])) if d.shape != o.shape else d
        psnr_vals.append(psnr_y(o, d_r))
        ssim_vals.append(ssim_y(o, d_r))
        ms_ssim_vals.append(ms_ssim_y(o, d_r))
    return {'psnr_y_mean': round(float(np.mean(psnr_vals)), 2), 'psnr_y_min': round(float(np.min(psnr_vals)), 2), 'psnr_y_max': round(float(np.max(psnr_vals)), 2), 'ssim_mean': round(float(np.nanmean(ssim_vals)), 4), 'ssim_min': round(float(np.nanmin(ssim_vals)), 4), 'ssim_max': round(float(np.nanmax(ssim_vals)), 4), 'ms_ssim_mean': round(float(np.nanmean(ms_ssim_vals)), 4), 'ms_ssim_min': round(float(np.nanmin(ms_ssim_vals)), 4), 'ms_ssim_max': round(float(np.nanmax(ms_ssim_vals)), 4)}

def save_extreme_metric_frames(originals: List[np.ndarray], decoded: List[np.ndarray], out_dir: str='metric_extreme_frames') -> dict:
    if not originals or not decoded:
        return {}
    os.makedirs(out_dir, exist_ok=True)

    def ensure_uint8_bgr(img: np.ndarray) -> np.ndarray:
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.dtype != np.uint8:
            arr = arr.astype(np.float32)
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr
    frame_data = []
    for idx, (orig, dec) in enumerate(zip(originals, decoded)):
        orig_bgr = ensure_uint8_bgr(orig)
        dec_bgr = ensure_uint8_bgr(dec)
        if dec_bgr.shape[:2] != orig_bgr.shape[:2]:
            dec_bgr = cv2.resize(dec_bgr, (orig_bgr.shape[1], orig_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        p = psnr_y(orig_bgr, dec_bgr)
        s = ssim_y(orig_bgr, dec_bgr)
        frame_data.append({'idx': idx, 'orig_bgr': orig_bgr, 'dec_bgr': dec_bgr, 'psnr_y': p, 'ssim': s})
    results = {}

    def save_one(metric_name: str, mode: str, item: dict) -> None:
        idx = item['idx']
        orig_bgr = item['orig_bgr']
        dec_bgr = item['dec_bgr']
        value = item[metric_name]
        prefix = f'{metric_name}_{mode}_frame_{idx:04d}'
        orig_path = os.path.join(out_dir, f'{prefix}_original.png')
        dec_path = os.path.join(out_dir, f'{prefix}_decoded.png')
        cmp_path = os.path.join(out_dir, f'{prefix}_compare.png')
        separator = np.full((orig_bgr.shape[0], 8, 3), 255, dtype=np.uint8)
        compare = np.concatenate([orig_bgr, separator, dec_bgr], axis=1)
        cv2.putText(compare, 'Original', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(compare, 'Decoded', (orig_bgr.shape[1] + 18, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        metric_label = f'{metric_name.upper()} {mode}: {value:.4f}'
        cv2.putText(compare, metric_label, (10, compare.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imwrite(orig_path, orig_bgr)
        cv2.imwrite(dec_path, dec_bgr)
        cv2.imwrite(cmp_path, compare)
        results[f'{metric_name}_{mode}'] = {'frame_index': idx, 'value': float(value), 'original': orig_path, 'decoded': dec_path, 'compare': cmp_path}
    psnr_vals = np.array([x['psnr_y'] for x in frame_data], dtype=np.float32)
    ssim_vals = np.array([x['ssim'] for x in frame_data], dtype=np.float32)
    psnr_min_i = int(np.nanargmin(psnr_vals))
    psnr_max_i = int(np.nanargmax(psnr_vals))
    save_one('psnr_y', 'min', frame_data[psnr_min_i])
    save_one('psnr_y', 'max', frame_data[psnr_max_i])
    if not np.all(np.isnan(ssim_vals)):
        ssim_min_i = int(np.nanargmin(ssim_vals))
        ssim_max_i = int(np.nanargmax(ssim_vals))
        save_one('ssim', 'min', frame_data[ssim_min_i])
        save_one('ssim', 'max', frame_data[ssim_max_i])
    return results

def compute_vmaf_ffmpeg(original_path: str, decoded_path: str, log_path: str='vmaf_report.json') -> Optional[float]:
    if shutil.which('ffmpeg') is None:
        return None
    log_path_safe = log_path.replace('\\', '/')
    cmd = ['ffmpeg', '-y', '-i', decoded_path, '-i', original_path, '-lavfi', f'[0:v][1:v]libvmaf=log_fmt=json:log_path={log_path_safe}', '-f', 'null', '-']
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            return None
        with open(log_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return float(data['pooled_metrics']['vmaf']['mean'])
    except Exception:
        return None

def run_experiments(base_cfg: CodecConfig, test_accel: bool=True) -> List[dict]:
    filter_modes = ['none', 'gaussian', 'wavelet']
    pyramid_modes = ['classical', 'mra']
    chroma_modes = ['420', '422', '444']
    accel_modes = ['none', 'cpu']
    if CUPY_OK:
        accel_modes.append('gpu')
    if not test_accel:
        accel_modes = ['none']
    cap = cv2.VideoCapture(base_cfg.input_path)
    originals: List[np.ndarray] = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        originals.append(f)
        if base_cfg.max_frames and len(originals) >= base_cfg.max_frames:
            break
    cap.release()
    results: List[dict] = []
    for accel in accel_modes:
        for fmode in filter_modes:
            for pmode in pyramid_modes:
                for cmode in chroma_modes:
                    cfg = CodecConfig(input_path=base_cfg.input_path, block_size=base_cfg.block_size, search_range=base_cfg.search_range, pyramid_levels=base_cfg.pyramid_levels, quant_step=base_cfg.quant_step, max_frames=base_cfg.max_frames, filter_mode=fmode, pyramid_mode=pmode, chroma_mode=cmode, accel_mode=accel)
                    label = f'accel={accel:<4}  filter={fmode:<8}  pyramid={pmode:<10}  chroma={cmode}'
                    enc = Encoder(cfg)
                    stream = enc.encode()
                    dec = Decoder()
                    frames = dec.decode(stream)
                    m = compute_metrics(originals[:len(frames)], frames)
                    row = {'accel': accel, 'filter': fmode, 'pyramid': pmode, 'chroma': cmode, 'label': label, 'psnr_db': m['psnr_y_mean'], 'size_kb': round(len(stream) / 1024, 1), 'enc_s': enc.stats['encode_time_s'], 'dec_s': dec.stats['decode_time_s'], 'enc_fps': enc.stats['fps_enc']}
                    results.append(row)
    return results

def save_video(frames: List[np.ndarray], path: str, fps: float=25.0) -> None:
    if not frames:
        return
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    vw = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for fr in frames:
        vw.write(fr)
    vw.release()

def load_frames(path: str, max_n: Optional[int]) -> List[np.ndarray]:
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        out.append(f)
        if max_n and len(out) >= max_n:
            break
    cap.release()
    return out

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('--output', default='output.bin')
    p.add_argument('--block-size', type=int, default=64)
    p.add_argument('--search-range', type=int, default=4)
    p.add_argument('--pyramid-levels', type=int, default=3)
    p.add_argument('--quant-step', type=int, default=20)
    p.add_argument('--max-frames', type=int, default=None)
    p.add_argument('--filter', choices=['none', 'gaussian', 'wavelet'], default='none')
    p.add_argument('--pyramid', choices=['classical', 'mra'], default='classical')
    p.add_argument('--chroma', choices=['420', '422', '444'], default='420')
    p.add_argument('--accel', choices=['none', 'cpu', 'gpu'], default='none')
    p.add_argument('--experiment', action='store_true')
    p.add_argument('--no-accel-exp', action='store_true')
    p.add_argument('--save-decoded', action='store_true')
    p.add_argument('--vmaf', action='store_true')
    p.add_argument('--vmaf-log', default='vmaf_report.json')
    p.add_argument('--save-extreme-frames', action='store_true')
    return p

def main() -> None:
    args = _build_parser().parse_args()
    if args.accel == 'gpu' and (not (CUPY_OK or CUDA_DIAMOND_OK)):
        args.accel = 'none'
    base_cfg = CodecConfig(input_path=args.input, output_path=args.output, block_size=args.block_size, search_range=args.search_range, pyramid_levels=args.pyramid_levels, quant_step=args.quant_step, max_frames=args.max_frames, filter_mode=args.filter, pyramid_mode=args.pyramid, chroma_mode=args.chroma, accel_mode=args.accel)
    if args.experiment:
        run_experiments(base_cfg, test_accel=not args.no_accel_exp)
        return
    enc = Encoder(base_cfg)
    stream = enc.encode()
    with open(args.output, 'wb') as f:
        f.write(stream)
    dec = Decoder()
    frames = dec.decode(stream)
    out_mp4 = None
    if args.save_decoded or args.vmaf:
        cap_tmp = cv2.VideoCapture(args.input)
        fps = cap_tmp.get(cv2.CAP_PROP_FPS) or 25.0
        cap_tmp.release()
        out_mp4 = args.output.replace('.bin', f'_{args.accel}_decoded.mp4')
        save_video(frames, out_mp4, fps)
    if args.vmaf and out_mp4 is not None:
        compute_vmaf_ffmpeg(original_path=args.input, decoded_path=out_mp4, log_path=args.vmaf_log)
    if args.save_extreme_frames:
        originals = load_frames(args.input, args.max_frames)
        save_extreme_metric_frames(originals[:len(frames)], frames, out_dir='metric_extreme_frames')
if __name__ == '__main__':
    main()
