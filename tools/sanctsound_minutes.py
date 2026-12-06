"""Turn NOAA SanctSound audio into per-minute deci-decade band power (25 bands).

Public NOAA/ONMS data (gs://noaa-passive-bioacoustic/sanctsound), declared as
external data. Uses the same per-minute band power recipe as the challenge
starter notebook (2 s Hann periodograms, 30 per minute, linear mean).
Audio is resampled to 32 kHz first (top band edge 8.9 kHz).

Usage: python3 sanctsound_minutes.py FILE.flac OUT.npz
Writes start time (from file name), minute power array (minutes, 25), uncalibrated.
"""
import re, subprocess, sys
from datetime import datetime, timezone
import numpy as np

FS = 32000
SEG = 2 * FS
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))


def band_matrix():
    f = np.fft.rfftfreq(SEG, 1 / FS)
    m = np.zeros((f.size, 25))
    for b, c in enumerate(CENTRES):
        lo, hi = c / 10 ** 0.05, c * 10 ** 0.05
        m[(f >= lo) & (f < hi), b] = 1.0
    return m


def file_start(name):
    """Start time from either SanctSound naming: ..._20181115T200000Z.flac or ..._190501170000.flac"""
    m = re.search(r"_(\d{8}T\d{6})Z", name)
    if m:
        t = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")
    else:
        m = re.search(r"_(\d{12})\.flac$", name)
        if not m:
            return None
        t = datetime.strptime(m.group(1), "%y%m%d%H%M%S")
    return t.replace(tzinfo=timezone.utc).timestamp()


def main(src, out):
    start = file_start(src)
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", src, "-ac", "1", "-ar", str(FS), "-f", "f32le", "-"],
        stdout=subprocess.PIPE)
    win = np.hanning(SEG)
    norm = 1.0 / (FS * (win ** 2).sum())
    B = band_matrix()
    df = FS / SEG
    minute_bytes = 60 * FS * 4
    rows = []
    while True:
        buf = proc.stdout.read(minute_bytes)
        if len(buf) < minute_bytes:
            break
        x = np.frombuffer(buf, dtype=np.float32).astype(np.float64).reshape(30, SEG)
        x = x - x.mean(axis=1, keepdims=True)
        p = np.abs(np.fft.rfft(x * win, axis=1)) ** 2 * norm
        p[:, 1:-1] *= 2
        rows.append((p @ B).mean(axis=0) * df)
    proc.wait()
    np.savez_compressed(out, start=start, power=np.array(rows, dtype=np.float64))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
