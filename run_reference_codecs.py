import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np
import video_codec_v2 as vc

@dataclass(frozen=True)
class CodecDef:
    name: str
    encoder: str
    crf: Tuple[int, ...]
    extra: Tuple[str, ...]
    preset: str
    ext: str = '.mkv'
    fallback_for: Optional[str] = None
REFERENCE_CODECS: Tuple[CodecDef, ...] = (CodecDef(name='x264', encoder='libx264', crf=(18, 23, 28, 35, 40), extra=('-preset', 'medium'), preset='medium'), CodecDef(name='x265', encoder='libx265', crf=(18, 23, 28, 35, 40), extra=('-preset', 'medium', '-x265-params', 'log-level=error'), preset='medium'), CodecDef(name='vp9', encoder='libvpx-vp9', crf=(20, 30, 40, 50), extra=('-b:v', '0', '-deadline', 'good', '-cpu-used', '2', '-row-mt', '1'), preset='good/cpu-used=2'), CodecDef(name='svtav1', encoder='libsvtav1', crf=(25, 35, 45, 55), extra=('-preset', '8'), preset='8'), CodecDef(name='aomav1', encoder='libaom-av1', crf=(25, 35, 45, 55), extra=('-b:v', '0', '-cpu-used', '6', '-row-mt', '1'), preset='cpu-used=6', fallback_for='svtav1'))
COLUMNS = ['timestamp', 'video', 'codec', 'encoder', 'preset', 'crf', 'status', 'error', 'n_frames', 'width', 'height', 'fps_video', 'enc_time_s', 'dec_time_s', 'enc_fps', 'dec_fps', 'stream_kb', 'input_file_kb', 'raw_rgb_kb', 'raw_yuv420_kb', 'cr_vs_input', 'cr_vs_raw_rgb', 'cr_vs_raw_yuv420', 'bitrate_kbps', 'psnr_y_mean', 'psnr_y_min', 'psnr_y_max', 'ssim_mean', 'ssim_min', 'ssim_max', 'ms_ssim_mean', 'ms_ssim_min', 'ms_ssim_max', 'vmaf']

def ffmpeg_available_encoders() -> set:
    if shutil.which('ffmpeg') is None:
        sys.exit(1)
    out = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'], capture_output=True, text=True).stdout
    return {line.split()[1] for line in out.splitlines() if line.strip().startswith('V')}

def select_codecs() -> List[CodecDef]:
    avail = ffmpeg_available_encoders()
    chosen: List[CodecDef] = []
    names: Set[str] = set()
    for c in REFERENCE_CODECS:
        if c.fallback_for and c.fallback_for in names:
            continue
        if c.encoder in avail:
            chosen.append(c)
            names.add(c.name)
    return chosen

def load_video_frames(path: str, max_frames: Optional[int]) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f'Nie można otworzyć: {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        frames.append(f)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise RuntimeError(f'Brak klatek w pliku: {path}')
    return (frames, float(fps))

def read_frames_from_file(path: str, n: int) -> List[np.ndarray]:

    def _read(p):
        cap = cv2.VideoCapture(p)
        out = []
        while len(out) < n:
            ret, f = cap.read()
            if not ret:
                break
            out.append(f)
        cap.release()
        return out
    frames = _read(path)
    if len(frames) >= n:
        return frames
    with tempfile.TemporaryDirectory(prefix='dec_') as td:
        tmp = os.path.join(td, 'dec.avi')
        r = subprocess.run(['ffmpeg', '-y', '-i', path, '-frames:v', str(n), '-c:v', 'ffv1', tmp], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError('Nie udało się zdekodować pliku referencyjnego (brak wsparcia dekodera w OpenCV i ffmpeg).')
        frames = _read(tmp)
    if len(frames) < n:
        raise RuntimeError(f'Zdekodowano {len(frames)}/{n} klatek.')
    return frames

def per_frame_metrics(originals, decoded) -> Dict[str, np.ndarray]:
    n = min(len(originals), len(decoded))
    psnr = np.empty(n)
    ssim = np.empty(n)
    mss = np.empty(n)
    for i in range(n):
        o, d = (originals[i], decoded[i])
        if d.shape != o.shape:
            d = cv2.resize(d, (o.shape[1], o.shape[0]))
        psnr[i] = vc.psnr_y(o, d)
        ssim[i] = vc.ssim_y(o, d)
        mss[i] = vc.ms_ssim_y(o, d)
    return {'psnr_y': psnr, 'ssim': ssim, 'ms_ssim': mss}

def compute_vmaf(encoded_path: str, original_path: str, n: int) -> Optional[float]:
    with tempfile.TemporaryDirectory(prefix='vmaf_') as td:
        log_p = os.path.join(td, 'vmaf.json')
        cmd = ['ffmpeg', '-y', '-i', encoded_path, '-i', original_path, '-lavfi', f'[0:v]trim=end_frame={n}[d];[1:v]trim=end_frame={n}[r];[d][r]libvmaf=log_fmt=json:log_path=' + log_p.replace('\\', '/'), '-f', 'null', '-']
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            return None
        try:
            with open(log_p, encoding='utf-8') as f:
                return float(json.load(f)['pooled_metrics']['vmaf']['mean'])
        except Exception:
            return None

def run_one(video_path: str, stem: str, originals, fps: float, codec: CodecDef, crf: int, args) -> dict:
    h, w = originals[0].shape[:2]
    n = len(originals)
    row = dict(timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'), video=stem, codec=codec.name, encoder=codec.encoder, preset=codec.preset, crf=crf, status='ok', error='', n_frames=n, width=w, height=h, fps_video=round(fps, 3), vmaf='')
    with tempfile.TemporaryDirectory(prefix='refenc_') as td:
        enc_path = os.path.join(td, 'enc' + codec.ext)
        cmd_enc = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', video_path, '-frames:v', str(n), '-pix_fmt', 'yuv420p', '-an', '-c:v', codec.encoder, '-crf', str(crf)] + list(codec.extra) + [enc_path]
        t0 = time.perf_counter()
        r = subprocess.run(cmd_enc, capture_output=True, text=True)
        enc_t = time.perf_counter() - t0
        if r.returncode != 0 or not os.path.exists(enc_path):
            raise RuntimeError(f'ffmpeg encode: {r.stderr[-200:]}')
        t0 = time.perf_counter()
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', enc_path, '-f', 'null', '-'], capture_output=True, text=True)
        dec_t = time.perf_counter() - t0
        stream_b = os.path.getsize(enc_path)
        input_b = os.path.getsize(video_path)
        raw_rgb_b = n * w * h * 3
        raw_yuv_b = int(n * w * h * 1.5)
        duration = n / fps if fps > 0 else 0
        row.update(enc_time_s=round(enc_t, 3), dec_time_s=round(dec_t, 3), enc_fps=round(n / enc_t, 2) if enc_t > 0 else 0, dec_fps=round(n / dec_t, 2) if dec_t > 0 else 0, stream_kb=round(stream_b / 1024, 1), input_file_kb=round(input_b / 1024, 1), raw_rgb_kb=round(raw_rgb_b / 1024, 1), raw_yuv420_kb=round(raw_yuv_b / 1024, 1), cr_vs_input=round(input_b / stream_b, 4), cr_vs_raw_rgb=round(raw_rgb_b / stream_b, 4), cr_vs_raw_yuv420=round(raw_yuv_b / stream_b, 4), bitrate_kbps=round(stream_b * 8 / 1000 / duration, 1) if duration else 0)
        decoded = read_frames_from_file(enc_path, n)
        m = per_frame_metrics(originals, decoded)
        row.update(psnr_y_mean=round(float(np.nanmean(m['psnr_y'])), 3), psnr_y_min=round(float(np.nanmin(m['psnr_y'])), 3), psnr_y_max=round(float(np.nanmax(m['psnr_y'])), 3), ssim_mean=round(float(np.nanmean(m['ssim'])), 5), ssim_min=round(float(np.nanmin(m['ssim'])), 5), ssim_max=round(float(np.nanmax(m['ssim'])), 5), ms_ssim_mean=round(float(np.nanmean(m['ms_ssim'])), 5), ms_ssim_min=round(float(np.nanmin(m['ms_ssim'])), 5), ms_ssim_max=round(float(np.nanmax(m['ms_ssim'])), 5))
        if args.vmaf:
            v = compute_vmaf(enc_path, video_path, n)
            row['vmaf'] = round(v, 3) if v is not None else ''
        del decoded, m
    return row

def _srow(row: dict) -> Dict[str, str]:
    return {str(k): '' if v is None else str(v) for k, v in row.items()}
CMP_COLS = ['source', 'video', 'wariant', 'parametry', 'bitrate_kbps', 'stream_kb', 'cr_vs_raw_yuv420', 'psnr_y_mean', 'ssim_mean', 'ms_ssim_mean', 'vmaf', 'enc_time_s', 'dec_time_s', 'enc_fps']

def write_comparison(out_dir: str, my_summary_path: str, include_all: bool=False):
    ref_path = os.path.join(out_dir, 'results_reference.csv')
    rows_out: List[Dict[str, str]] = []
    with open(ref_path, newline='', encoding='utf-8') as f:
        for r in (_srow(x) for x in csv.DictReader(f)):
            if r['status'] != 'ok':
                continue
            rows_out.append(dict(source=r['codec'], video=r['video'], wariant=f"{r['codec']}-crf{r['crf']}", parametry=f"crf={r['crf']}, preset={r['preset']}", **{k: r.get(k, '') for k in CMP_COLS[4:]}))
    if my_summary_path and os.path.exists(my_summary_path):
        with open(my_summary_path, newline='', encoding='utf-8') as f:
            mine: List[Dict[str, str]] = [r for r in (_srow(x) for x in csv.DictReader(f)) if r['status'] == 'ok']
        by_video: Dict[str, List[Dict[str, str]]] = {}
        for r in mine:
            by_video.setdefault(r['video'], []).append(r)
        for video, rs in by_video.items():
            nf_common = Counter((r['n_frames'] for r in rs)).most_common(1)[0][0]
            rs = [r for r in rs if r['n_frames'] == nf_common]
            latest: Dict[str, Dict[str, str]] = {}
            for r in sorted(rs, key=lambda r: r['timestamp']):
                latest[r['cfg_hash']] = r
            rs = list(latest.values())
            picked: Dict[str, Dict[str, str]] = {}
            if include_all:
                for r in rs:
                    picked[r['cfg_hash']] = r
            for r in rs:
                if r['part'] == 'baseline':
                    picked[r['cfg_hash']] = r
            best_p = max(rs, key=lambda r: float(r['psnr_y_mean']))
            picked[best_p['cfg_hash']] = best_p
            best_s = min(rs, key=lambda r: float(r['stream_kb']))
            picked[best_s['cfg_hash']] = best_s
            for r in rs:
                if r['part'] == 'sweep' and r['label'].startswith('quant_step'):
                    picked[r['cfg_hash']] = r
            for tag, r in picked.items():
                rows_out.append(dict(source='prototyp', video=video, wariant=f"prototyp:{r['label']}", parametry=f"b={r['block_size']} sr={r['search_range']} L={r['pyramid_levels']} q={r['quant_step']} f={r['filter_mode']} ch={r['chroma_mode']} acc={r['accel_mode']}", **{k: r.get(k, '') for k in CMP_COLS[4:]}))
    rows_out.sort(key=lambda r: (r['video'], r['source'], r['wariant']))
    p_std = os.path.join(out_dir, 'porownanie.csv')
    with open(p_std, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=CMP_COLS)
        w.writeheader()
        w.writerows(rows_out)
    p_pl = os.path.join(out_dir, 'porownanie_excel_pl.csv')
    with open(p_pl, 'w', newline='', encoding='utf-8-sig') as f:
        f.write(';'.join(CMP_COLS) + '\n')
        for r in rows_out:
            cells = []
            for c in CMP_COLS:
                v = str(r.get(c, ''))
                if v.replace('.', '', 1).replace('-', '', 1).isdigit():
                    v = v.replace('.', ',')
                cells.append(v.replace(';', ','))
            f.write(';'.join(cells) + '\n')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('videos', nargs='+')
    ap.add_argument('--max-frames', type=int, default=None)
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--vmaf', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--compare-with', default=None, metavar='results_summary.csv')
    ap.add_argument('--compare-all', action='store_true')
    args = ap.parse_args()
    codecs = select_codecs()
    videos = []
    for pat in args.videos:
        hits = glob.glob(pat)
        videos.extend(hits if hits else [pat])
    videos = list(dict.fromkeys((os.path.abspath(v) for v in videos)))
    out_dir = args.out_dir or f'results_ref_{datetime.now():%Y%m%d_%H%M%S}'
    os.makedirs(out_dir, exist_ok=True)
    std_path = os.path.join(out_dir, 'results_reference.csv')
    pl_path = os.path.join(out_dir, 'results_reference_excel_pl.csv')
    done: Set[Tuple[str, str, str, str]] = set()
    if args.resume and os.path.exists(std_path):
        with open(std_path, newline='', encoding='utf-8') as f:
            for r in (_srow(x) for x in csv.DictReader(f)):
                if r['status'] == 'ok':
                    done.add((r['video'], r['codec'], r['crf'], r['n_frames']))
    mode = 'a' if args.resume and os.path.exists(std_path) else 'w'
    f_std = open(std_path, mode, newline='', encoding='utf-8')
    w_std = csv.DictWriter(f_std, fieldnames=COLUMNS)
    f_pl = open(pl_path, mode, newline='', encoding='utf-8-sig')
    if mode == 'w':
        w_std.writeheader()
        f_pl.write(';'.join(COLUMNS) + '\n')
    try:
        for vpath in videos:
            stem = os.path.splitext(os.path.basename(vpath))[0]
            try:
                originals, fps = load_video_frames(vpath, args.max_frames)
            except Exception:
                continue
            n = len(originals)
            for codec in codecs:
                for crf in codec.crf:
                    if (stem, codec.name, str(crf), str(n)) in done:
                        continue
                    try:
                        row = run_one(vpath, stem, originals, fps, codec, crf, args)
                    except KeyboardInterrupt:
                        raise
                    except Exception as e:
                        row = dict(timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'), video=stem, codec=codec.name, encoder=codec.encoder, preset=codec.preset, crf=crf, status='blad', error=str(e)[:200], n_frames=n)
                    w_std.writerow(row)
                    f_std.flush()
                    cells = []
                    for c in COLUMNS:
                        v = row.get(c, '')
                        if isinstance(v, float):
                            v = f'{v:.6f}'.rstrip('0').rstrip('.').replace('.', ',')
                        cells.append(str(v).replace(';', ','))
                    f_pl.write(';'.join(cells) + '\n')
                    f_pl.flush()
            del originals
    except KeyboardInterrupt:
        pass
    finally:
        f_std.close()
        f_pl.close()
        if args.compare_with is not None:
            write_comparison(out_dir, args.compare_with, args.compare_all)
if __name__ == '__main__':
    main()
