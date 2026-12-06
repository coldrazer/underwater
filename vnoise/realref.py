"""Real vessel-passage references from NOAA SanctSound recordings (declared external data).

The test additions are real recorded passages (VTUAD clips, median ~5 min) reduced to
minute band power, with "time trajectories, relative acoustic channel and energy varied"
(starter notebook). We mimic that with a different public archive:
  * passages = minutes inside SanctSound "ships" detection intervals, raw band power
    (ship plus the recorder's own ambient, as in the test references);
  * clip = a contiguous 3-10 minute chunk of a passage, biased to its loudest part;
  * time trajectory = resampled by a random factor 0.6-2.5, optionally reversed,
    placed at a random offset, partly outside the window allowed;
  * channel = smooth random gain over frequency (tilt + low-order wiggle, +-~6 dB);
  * a few references are ship-free ambient chunks (VTUAD has a background class).
Energy is set later by mix.py so the share label stays exact.
"""
from __future__ import annotations

import csv, glob, os, re
from datetime import datetime, timezone

import numpy as np

from .common import N_BAND, N_MIN

LOGF = np.linspace(-1, 1, N_BAND)


def _ts(s):
    return datetime.strptime(s.strip()[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


def _site_of(name):
    return re.search(r"SanctSound_([A-Z]{2}\d{2})_", name).group(1).lower()


class RealPassageBank:
    def __init__(self, root, sites=None, p_background=0.07, min_len=3):
        self.passages, self.ambient, self.psite, self.asite = [], [], [], []
        intervals = {}
        for f in glob.glob(os.path.join(root, "ships_*.csv")):
            dep = os.path.basename(f)[6:-4]
            with open(f) as fh:
                intervals[dep] = [(_ts(r["ISOStartTime"]), _ts(r["ISOEndTime"])) for r in csv.DictReader(fh)]
        for f in sorted(glob.glob(os.path.join(root, "SanctSound_*.npz"))):
            name = os.path.basename(f)
            site = _site_of(name)
            if sites is not None and site not in sites:
                continue
            dep = re.search(r"SanctSound_([A-Z]{2}\d{2}_\d{2})_", name).group(1).lower()
            d = np.load(f)
            p, t0 = d["power"], float(d["start"])
            if len(p) == 0 or not np.all(np.isfinite(p)) or (p <= 0).any():
                continue
            tm = t0 + 60 * np.arange(len(p))  # minute start times
            ship = np.zeros(len(p), bool)
            for a, b in intervals.get(dep, []):
                # minute counts as ship if it lies wholly inside the detection
                ship |= (tm >= a) & (tm + 60 <= b)
                if a <= tm[-1] + 60 and b >= t0:
                    seg = np.where((tm >= a) & (tm + 60 <= b))[0]
                    if len(seg) >= min_len:
                        self.passages.append(p[seg])
                        self.psite.append(site)
            # ship-free runs, at least 5 min away from any detection
            near = np.zeros(len(p), bool)
            for a, b in intervals.get(dep, []):
                near |= (tm + 60 > a - 300) & (tm < b + 300)
            free = np.where(~near)[0]
            if len(free) >= 10:
                runs = np.split(free, np.where(np.diff(free) > 1)[0] + 1)
                for r in runs:
                    if len(r) >= min_len:
                        self.ambient.append(p[r])
                        self.asite.append(site)
        self.p_background = p_background if self.ambient else 0.0
        if not self.passages:
            raise ValueError("no passages found under " + root)

    def __len__(self):
        return len(self.passages)

    def sites(self):
        return sorted(set(self.psite))

    def _clip(self, rng, arr, loud_bias):
        L = len(arr)
        n = int(min(L, rng.integers(3, 11)))
        if loud_bias and L > n:
            e = arr.sum(axis=1)
            c = np.convolve(e, np.ones(n), "valid")
            w = c / c.sum()
            w = 0.5 * w + 0.5 / len(w)  # mostly loud part, some anywhere
            s = rng.choice(len(c), p=w)
        else:
            s = rng.integers(0, L - n + 1)
        return arr[s:s + n]

    def sample(self, rng):
        """(15, 25) linear power reference with arbitrary scale; zeros outside its span."""
        if rng.random() < self.p_background:
            src = self.ambient[rng.integers(len(self.ambient))]
            clip = self._clip(rng, src, False)
        else:
            src = self.passages[rng.integers(len(self.passages))]
            clip = self._clip(rng, src, True)
        if rng.random() < 0.5:
            clip = clip[::-1]
        # time trajectory: resample in log-power, then place
        factor = np.exp(rng.uniform(np.log(0.6), np.log(2.5)))
        m = int(np.clip(round(len(clip) * factor), 1, 30))
        x_old = np.linspace(0, 1, len(clip))
        x_new = np.linspace(0, 1, m)
        lc = np.log(clip)
        res = np.stack([np.interp(x_new, x_old, lc[:, b]) for b in range(N_BAND)], axis=1)
        res = np.exp(res)
        out = np.zeros((N_MIN, N_BAND))
        off = rng.integers(-m // 3, N_MIN - m + m // 3 + 1) if m < N_MIN else rng.integers(N_MIN - m, 1)
        for i in range(m):
            j = off + i
            if 0 <= j < N_MIN:
                out[j] = res[i]
        if out.sum() == 0:
            out[rng.integers(N_MIN)] = res[rng.integers(m)]
        # channel: smooth random gain over frequency
        g = rng.normal(0, 3.0) * LOGF + rng.normal(0, 1.5) * (LOGF ** 2 - 1 / 3) \
            + rng.normal(0, 1.0) * np.sin(np.pi * LOGF * rng.uniform(1, 3) + rng.uniform(0, 6.3))
        return out * 10 ** (g / 10)
