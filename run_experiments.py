import argparse
import csv
import gc
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import video_codec_v2 as vc
BASELINE = dict(block_size=16, search_range=16, pyramid_levels=3, quant_step=20, filter_mode='none', pyramid_mode='classical', chroma_mode='420')
SWEEPS_FULL = {'quant_step': [5, 10, 20, 35, 50, 70], 'block_size': [8, 16, 32, 64], 'search_range': [4, 8, 16, 32], 'pyramid_levels': [1, 2, 3, 4], 'pyramid_mode': ['classical', 'mra'], 'filter_mode': ['none', 'gaussian', 'wavelet'], 'chroma_mode': ['420', '422', '444']}
SWEEPS_QUICK = {'quant_step': [10, 20, 50], 'block_size': [16, 64], 'search_range': [4, 16], 'pyramid_levels': [1, 3], 'pyramid_mode': ['classical', 'mra'], 'filter_mode': ['none', 'gaussian', 'wavelet'], 'chroma_mode': ['420', '444']}
INTERACTIONS_FULL = [('quant_step', [10, 20, 50], 'chroma_mode', ['420', '422', '444']), ('filter_mode', ['none', 'gaussian', 'wavelet'], 'pyramid_mode', ['classical', 'mra'])]
INTERACTIONS_QUICK = [('quant_step', [10, 50], 'chroma_mode', ['420', '444'])]
ACCEL_BENCH_CONFIGS = [('bazowa', dict()), ('ciezka', dict(block_size=8, search_range=32)), ('lekka', dict(block_size=64, search_range=4))]
SWEEP_ACCEL = 'cpu'
EXTREME_METRICS = ['psnr_y', 'ssim']

def _cfg_hash(cfg: dict) -> str:
    s = json.dumps(cfg, sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:10]

def available_accel_modes() -> List[str]:
    modes = ['none', 'cpu']
    if getattr(vc, 'CUPY_OK', False) or getattr(vc, 'CUDA_DIAMOND_OK', False):
        modes.append('gpu')
    return modes

def build_plan(preset: str) -> List[dict]:
    sweeps = SWEEPS_FULL if preset == 'full' else SWEEPS_QUICK
    inters = INTERACTIONS_FULL if preset == 'full' else INTERACTIONS_QUICK
    accels = available_accel_modes()
    sweep_accel = SWEEP_ACCEL if SWEEP_ACCEL in accels else 'none'
    plan: List[dict] = []
    seen: Dict[str, int] = {}

    def add(part: str, label: str, overrides: dict, accel: str, force: bool=False):
        cfg = dict(BASELINE)
        cfg.update(overrides)
        cfg['accel_mode'] = accel
        h = _cfg_hash({**cfg, '_part': part} if force else cfg)
        if h in seen and (not force):
            return
        exp_id = len(plan)
        seen[h] = exp_id
        plan.append(dict(exp_id=exp_id, part=part, label=label, config=cfg, cfg_hash=h))
    add('baseline', 'baseline', {}, sweep_accel)
    for param, values in sweeps.items():
        for v in values:
            add('sweep', f'{param}-{v}', {param: v}, sweep_accel)
    for pA, valsA, pB, valsB in inters:
        for a in valsA:
            for b in valsB:
                add('interakcja', f'{pA}-{a}__{pB}-{b}', {pA: a, pB: b}, sweep_accel)
    for name, overrides in ACCEL_BENCH_CONFIGS:
        for accel in accels:
            add('accel', f'{name}__accel-{accel}', overrides, accel, force=True)
    return plan

def load_video_frames(path: str, max_frames: Optional[int]) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f'Nie można otworzyć pliku wideo: {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames: List[np.ndarray] = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        frames.append(f)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise RuntimeError(f'Plik nie zawiera klatek: {path}')
    return (frames, float(fps))

def per_frame_metrics(originals: List[np.ndarray], decoded: List[np.ndarray]) -> Dict[str, np.ndarray]:
    n = min(len(originals), len(decoded))
    psnr = np.empty(n, dtype=np.float64)
    ssim = np.empty(n, dtype=np.float64)
    mss = np.empty(n, dtype=np.float64)
    for i in range(n):
        o, d = (originals[i], decoded[i])
        if d.shape != o.shape:
            d = cv2.resize(d, (o.shape[1], o.shape[0]))
        psnr[i] = vc.psnr_y(o, d)
        ssim[i] = vc.ssim_y(o, d)
        mss[i] = vc.ms_ssim_y(o, d)
    return {'psnr_y': psnr, 'ssim': ssim, 'ms_ssim': mss}

def _compare_image(orig: np.ndarray, dec: np.ndarray, caption: str) -> np.ndarray:
    if dec.shape != orig.shape:
        dec = cv2.resize(dec, (orig.shape[1], orig.shape[0]))
    sep = np.full((orig.shape[0], 8, 3), 255, dtype=np.uint8)
    cmp_img = np.concatenate([orig, sep, dec], axis=1)
    cv2.putText(cmp_img, 'Original', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(cmp_img, 'Decoded', (orig.shape[1] + 18, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(cmp_img, caption, (10, cmp_img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return cmp_img

def save_extreme_frames(originals, decoded, metrics: Dict[str, np.ndarray], out_dir: str, save_separate: bool) -> Dict[str, dict]:
    os.makedirs(out_dir, exist_ok=True)
    info: Dict[str, dict] = {}
    for metric in EXTREME_METRICS:
        vals = metrics[metric]
        if np.all(np.isnan(vals)):
            continue
        for mode, idx in (('min', int(np.nanargmin(vals))), ('max', int(np.nanargmax(vals)))):
            val = float(vals[idx])
            o, d = (originals[idx], decoded[idx])
            caption = f'{metric.upper()} {mode}: {val:.4f}  (klatka {idx})'
            base = f'{metric}_{mode}_f{idx:04d}'
            cmp_path = os.path.join(out_dir, base + '_compare.png')
            cv2.imwrite(cmp_path, _compare_image(o, d, caption))
            if save_separate:
                cv2.imwrite(os.path.join(out_dir, base + '_original.png'), o)
                d_s = d if d.shape == o.shape else cv2.resize(d, (o.shape[1], o.shape[0]))
                cv2.imwrite(os.path.join(out_dir, base + '_decoded.png'), d_s)
            info[f'{metric}_{mode}'] = dict(frame=idx, value=val, path=cmp_path)
    return info

def compute_vmaf(originals: List[np.ndarray], decoded: List[np.ndarray], fps: float) -> Optional[float]:
    if shutil.which('ffmpeg') is None:
        return None
    h, w = originals[0].shape[:2]
    n = min(len(originals), len(decoded))

    def _write(frames, path, fourcc):
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if not vw.isOpened():
            return False
        for f in frames[:n]:
            if f.shape[:2] != (h, w):
                f = cv2.resize(f, (w, h))
            vw.write(f)
        vw.release()
        return os.path.getsize(path) > 0
    with tempfile.TemporaryDirectory(prefix='vmaf_') as td:
        for fourcc, ext in (('FFV1', '.avi'), ('mp4v', '.mp4')):
            ref_p = os.path.join(td, 'ref' + ext)
            dis_p = os.path.join(td, 'dis' + ext)
            if _write(originals, ref_p, fourcc) and _write(decoded, dis_p, fourcc):
                break
        else:
            return None
        log_p = os.path.join(td, 'vmaf.json')
        cmd = ['ffmpeg', '-y', '-i', dis_p, '-i', ref_p, '-lavfi', f'[0:v][1:v]libvmaf=log_fmt=json:log_path=' + log_p.replace('\\', '/'), '-f', 'null', '-']
        try:
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1800)
            if r.returncode != 0:
                return None
            with open(log_p, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return float(data['pooled_metrics']['vmaf']['mean'])
        except Exception:
            return None
SUMMARY_COLUMNS = ['timestamp', 'video', 'exp_id', 'part', 'label', 'cfg_hash', 'status', 'error', 'block_size', 'search_range', 'pyramid_levels', 'quant_step', 'filter_mode', 'pyramid_mode', 'chroma_mode', 'accel_mode', 'n_frames', 'width', 'height', 'fps_video', 'enc_time_s', 'dec_time_s', 'enc_fps', 'dec_fps', 'stream_kb', 'input_file_kb', 'raw_rgb_kb', 'raw_yuv420_kb', 'cr_vs_input', 'cr_vs_raw_rgb', 'cr_vs_raw_yuv420', 'bitrate_kbps', 'psnr_y_mean', 'psnr_y_min', 'psnr_y_max', 'ssim_mean', 'ssim_min', 'ssim_max', 'ms_ssim_mean', 'ms_ssim_min', 'ms_ssim_max', 'vmaf', 'psnr_y_min_frame', 'psnr_y_max_frame', 'ssim_min_frame', 'ssim_max_frame', 'frames_dir']

class CsvSink:

    def __init__(self, out_dir: str, resume: bool):
        self.std_path = os.path.join(out_dir, 'results_summary.csv')
        self.pl_path = os.path.join(out_dir, 'results_summary_excel_pl.csv')
        self.frames_path = os.path.join(out_dir, 'results_frames.csv')
        self.done: set = set()
        if resume and os.path.exists(self.std_path):
            with open(self.std_path, newline='', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    if row.get('status') == 'ok':
                        self.done.add((row['video'], row['cfg_hash']))
            mode = 'a'
        else:
            mode = 'w'
        self._std = open(self.std_path, mode, newline='', encoding='utf-8')
        self._std_w = csv.DictWriter(self._std, fieldnames=SUMMARY_COLUMNS)
        self._pl = open(self.pl_path, mode, newline='', encoding='utf-8-sig')
        self._fr = open(self.frames_path, mode, newline='', encoding='utf-8')
        self._fr_w = csv.writer(self._fr)
        if mode == 'w':
            self._std_w.writeheader()
            self._pl.write(';'.join(SUMMARY_COLUMNS) + '\n')
            self._fr_w.writerow(['video', 'exp_id', 'label', 'frame', 'psnr_y', 'ssim', 'ms_ssim'])

    def write_summary(self, row: dict):
        self._std_w.writerow(row)
        self._std.flush()
        cells = []
        for col in SUMMARY_COLUMNS:
            v = row.get(col, '')
            if isinstance(v, float):
                v = f'{v:.6f}'.rstrip('0').rstrip('.').replace('.', ',')
            cells.append(str(v).replace(';', ','))
        self._pl.write(';'.join(cells) + '\n')
        self._pl.flush()

    def write_frames(self, video: str, exp_id: int, label: str, metrics: Dict[str, np.ndarray]):
        n = len(metrics['psnr_y'])
        for i in range(n):
            self._fr_w.writerow([video, exp_id, label, i, f"{metrics['psnr_y'][i]:.4f}", f"{metrics['ssim'][i]:.6f}", f"{metrics['ms_ssim'][i]:.6f}"])
        self._fr.flush()

    def close(self):
        for f in (self._std, self._pl, self._fr):
            f.close()

def write_accel_speedup(out_dir: str):
    src = os.path.join(out_dir, 'results_summary.csv')
    rows = []
    with open(src, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['part'] == 'accel' and r['status'] == 'ok':
                rows.append(r)
    if not rows:
        return
    groups: Dict[tuple, Dict[str, float]] = {}
    for r in rows:
        base_label = r['label'].split('__accel-')[0]
        key = (r['video'], base_label)
        groups.setdefault(key, {})[r['accel_mode']] = float(r['enc_time_s'])
    path = os.path.join(out_dir, 'accel_speedup.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['video', 'config', 'enc_s_none', 'enc_s_cpu', 'enc_s_gpu', 'speedup_cpu', 'speedup_gpu'])
        for (video, name), t in sorted(groups.items()):
            none_t = t.get('none')
            w.writerow([video, name, t.get('none', ''), t.get('cpu', ''), t.get('gpu', ''), f"{none_t / t['cpu']:.2f}" if none_t and 'cpu' in t else '', f"{none_t / t['gpu']:.2f}" if none_t and 'gpu' in t else ''])

def run_single(video_path: str, video_stem: str, originals: List[np.ndarray], fps: float, exp: dict, args, out_dir: str, sink: CsvSink) -> dict:
    cfg_d = exp['config']
    cfg = vc.CodecConfig(input_path=video_path, max_frames=args.max_frames, **cfg_d)
    h, w = originals[0].shape[:2]
    n = len(originals)
    row = dict(timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'), video=video_stem, exp_id=exp['exp_id'], part=exp['part'], label=exp['label'], cfg_hash=exp['cfg_hash'], status='ok', error='', n_frames=n, width=w, height=h, fps_video=round(fps, 3), **cfg_d)
    enc = vc.Encoder(cfg)
    stream = enc.encode()
    dec = vc.Decoder()
    decoded = dec.decode(stream)
    stream_b = len(stream)
    input_b = os.path.getsize(video_path)
    raw_rgb_b = n * w * h * 3
    raw_yuv_b = int(n * w * h * 1.5)
    duration = n / fps if fps > 0 else 0
    row.update(enc_time_s=round(enc.stats['encode_time_s'], 3), dec_time_s=round(dec.stats['decode_time_s'], 3), enc_fps=enc.stats['fps_enc'], dec_fps=dec.stats['fps_dec'], stream_kb=round(stream_b / 1024, 1), input_file_kb=round(input_b / 1024, 1), raw_rgb_kb=round(raw_rgb_b / 1024, 1), raw_yuv420_kb=round(raw_yuv_b / 1024, 1), cr_vs_input=round(input_b / stream_b, 4) if stream_b else 0, cr_vs_raw_rgb=round(raw_rgb_b / stream_b, 4) if stream_b else 0, cr_vs_raw_yuv420=round(raw_yuv_b / stream_b, 4) if stream_b else 0, bitrate_kbps=round(stream_b * 8 / 1000 / duration, 1) if duration else 0)
    del stream
    m = per_frame_metrics(originals, decoded)
    row.update(psnr_y_mean=round(float(np.nanmean(m['psnr_y'])), 3), psnr_y_min=round(float(np.nanmin(m['psnr_y'])), 3), psnr_y_max=round(float(np.nanmax(m['psnr_y'])), 3), ssim_mean=round(float(np.nanmean(m['ssim'])), 5), ssim_min=round(float(np.nanmin(m['ssim'])), 5), ssim_max=round(float(np.nanmax(m['ssim'])), 5), ms_ssim_mean=round(float(np.nanmean(m['ms_ssim'])), 5), ms_ssim_min=round(float(np.nanmin(m['ms_ssim'])), 5), ms_ssim_max=round(float(np.nanmax(m['ms_ssim'])), 5), psnr_y_min_frame=int(np.nanargmin(m['psnr_y'])), psnr_y_max_frame=int(np.nanargmax(m['psnr_y'])), ssim_min_frame=int(np.nanargmin(m['ssim'])), ssim_max_frame=int(np.nanargmax(m['ssim'])), vmaf='')
    sink.write_frames(video_stem, exp['exp_id'], exp['label'], m)
    frames_dir = os.path.join(out_dir, 'frames', video_stem, f"{exp['exp_id']:03d}_{exp['part']}_{exp['label']}")
    save_extreme_frames(originals, decoded, m, frames_dir, save_separate=args.save_separate)
    row['frames_dir'] = os.path.relpath(frames_dir, out_dir)
    if args.vmaf:
        v = compute_vmaf(originals, decoded, fps)
        row['vmaf'] = round(v, 3) if v is not None else ''
    del decoded, m
    gc.collect()
    return row

def expand_video_args(video_args: List[str]) -> List[str]:
    videos: List[str] = []
    for pat in video_args:
        hits = glob.glob(pat)
        videos.extend(hits if hits else [pat])
    out, seen = ([], set())
    for v in videos:
        p = os.path.abspath(v)
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('videos', nargs='+')
    ap.add_argument('--preset', choices=['quick', 'full'], default='full')
    ap.add_argument('--max-frames', type=int, default=None)
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--vmaf', action='store_true')
    ap.add_argument('--save-separate', action='store_true')
    args = ap.parse_args()
    plan = build_plan(args.preset)
    videos = expand_video_args(args.videos)
    out_dir = args.out_dir or f'results_{datetime.now():%Y%m%d_%H%M%S}'
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'plan.csv'), 'w', newline='', encoding='utf-8') as f:
        wcsv = csv.writer(f)
        wcsv.writerow(['exp_id', 'part', 'label', 'cfg_hash'] + list(BASELINE.keys()) + ['accel_mode'])
        for e in plan:
            c = e['config']
            wcsv.writerow([e['exp_id'], e['part'], e['label'], e['cfg_hash']] + [c[k] for k in BASELINE] + [c['accel_mode']])
    with open(os.path.join(out_dir, 'env.txt'), 'w', encoding='utf-8') as f:
        f.write(f"data: {datetime.now()}\npython: {sys.version}\nnumpy: {np.__version__}\ncv2: {cv2.__version__}\nNUMBA_OK={getattr(vc, 'NUMBA_OK', None)}  CUPY_OK={getattr(vc, 'CUPY_OK', None)}  CUDA_DIAMOND_OK={getattr(vc, 'CUDA_DIAMOND_OK', None)}\npreset={args.preset}  max_frames={args.max_frames}\nfilmy: {videos}\n")
    sink = CsvSink(out_dir, resume=args.resume)
    try:
        for vpath in videos:
            stem = os.path.splitext(os.path.basename(vpath))[0]
            try:
                originals, fps = load_video_frames(vpath, args.max_frames)
            except Exception as e:
                for exp in plan:
                    sink.write_summary(dict(timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'), video=stem, exp_id=exp['exp_id'], part=exp['part'], label=exp['label'], cfg_hash=exp['cfg_hash'], status='blad_wideo', error=str(e)[:200]))
                continue
            for exp in plan:
                if (stem, exp['cfg_hash']) in sink.done:
                    continue
                try:
                    row = run_single(vpath, stem, originals, fps, exp, args, out_dir, sink)
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    row = dict(timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'), video=stem, exp_id=exp['exp_id'], part=exp['part'], label=exp['label'], cfg_hash=exp['cfg_hash'], status='blad', error=str(e)[:200], **exp['config'])
                sink.write_summary(row)
            del originals
            gc.collect()
    except KeyboardInterrupt:
        pass
    finally:
        sink.close()
        write_accel_speedup(out_dir)
if __name__ == '__main__':
    main()
