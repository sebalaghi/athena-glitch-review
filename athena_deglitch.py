"""Review and repair narrow, instrument-fixed anomalies in Demeter Athena projects."""
import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks
from sklearn.ensemble import IsolationForest

RECORD = re.compile(r"^\$old_group\s*=.*?(?=^\[record\])", re.M | re.S)
TOKEN = r"'((?:\\.|[^'\\])*)'|([^,]+)"

def array_match(record, key):
    return re.search(rf"^@{key}\s*=\s*\(([^\r\n]*)\);", record, re.M)

@dataclass
class Spectrum:
    match: re.Match
    settings: dict
    energy: np.ndarray
    mu: np.ndarray
    signal: np.ndarray | None

    @property
    def label(self):
        return self.settings.get("label", "Spectrum")

    @property
    def shift(self):
        return float(self.settings.get("bkg_eshift") or 0)

def parse_array(record, key):
    match = array_match(record, key)
    if not match:
        return None
    return np.asarray([float(value.strip().strip("'")) for value in match[1].split(",")])

def read_project(path):
    raw = Path(path).read_bytes()
    source = (gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw).decode("latin1")
    if "Athena project file" not in source:
        raise ValueError("Expected a text-format Demeter Athena project.")
    spectra = []
    for match in RECORD.finditer(source):
        record = match[0]
        args = array_match(record, "args")
        if args is None:
            continue
        tokens = [a or b.strip() for a, b in re.findall(TOKEN, args[1])]
        settings = dict(zip(tokens[::2], tokens[1::2]))
        if settings.get("is_xmu") != "1":
            continue
        energy, mu, signal = (parse_array(record, key) for key in ("x", "y", "signal"))
        if energy is None or mu is None or len(mu) != len(energy):
            raise ValueError("Invalid energy or absorption array.")
        if not np.all(np.isfinite(energy) & np.isfinite(mu)) or np.any(np.diff(energy) <= 0):
            raise ValueError("Expected finite absorption and strictly increasing energy.")
        spectra.append(Spectrum(match, settings, energy, mu, signal))
    if not spectra:
        raise ValueError("No supported absorption groups found.")
    return source, spectra

def candidates(spectra, edge, threshold=5.0, minimum_support=2):
    """Learn unusual local residual profiles and count hits on the acquisition axis."""
    grid = spectra[0].energy
    detected = []
    for spectrum in spectra:
        x, y = spectrum.energy, spectrum.mu
        if len(x) < 20:
            continue
        fraction = (x[1:-1] - x[:-2]) / (x[2:] - x[:-2])
        residual = y[1:-1] - (y[:-2] + fraction * (y[2:] - y[:-2]))
        scale = max(1.4826 * np.median(abs(residual - np.median(residual))), 1e-12)
        z = residual / scale
        features = np.column_stack((z, np.r_[0, z[:-1]], np.r_[z[1:], 0]))
        model = IsolationForest(n_estimators=64, random_state=17, contamination=0.05)
        protected = abs(x[1:-1] - (edge - spectrum.shift)) <= 25
        if np.count_nonzero(~protected) < 10:
            continue
        model.fit(features[~protected])
        score = model.decision_function(features)
        peaks = find_peaks(abs(z))[0]
        peaks = peaks[(abs(z[peaks]) >= threshold) & (score[peaks] < 0) & ~protected[peaks]]
        detected.append(x[peaks + 1])
    counts = np.zeros(len(grid), dtype=int)
    for hits in detected:
        nearby = np.zeros(len(grid), dtype=bool)
        for hit in hits:
            nearby |= abs(grid - hit) <= 1.8
        counts += nearby
    indices = np.flatnonzero(counts >= minimum_support)
    clusters = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    return [(float(np.mean(grid[c[counts[c] == counts[c].max()]])), int(counts[c].max()))
            for c in clusters if len(c)]

def repair(spectrum, windows):
    x, y = spectrum.energy, spectrum.mu
    mask = np.zeros(len(x), bool)
    for lo, hi in windows:
        mask |= (x >= lo) & (x <= hi)
    result = y.copy()
    indices = np.flatnonzero(mask)
    for run in np.split(indices, np.where(np.diff(indices) > 1)[0] + 1):
        if not len(run):
            continue
        left = np.flatnonzero(~mask[:run[0]])[-3:]
        right = np.flatnonzero(~mask[run[-1] + 1:])[:3] + run[-1] + 1
        if not len(left) or not len(right):
            raise ValueError("Repair windows must be bracketed by measured points.")
        anchors = np.r_[left, right]
        result[run] = PchipInterpolator(x[anchors], y[anchors])(x[run])
    return result, mask

def write_project(path, source, spectra, edits):
    for spectrum, (mu, mask) in reversed(list(zip(spectra, edits, strict=True))):
        if not mask.any():
            continue
        record = spectrum.match[0]
        fields = ["y"]
        if spectrum.signal is not None and np.array_equal(spectrum.signal, spectrum.mu):
            fields.append("signal")
        for key in fields:
            match = array_match(record, key)
            values = match[1].split(",")
            for index in np.flatnonzero(mask):
                values[index] = f"'{mu[index]:.17g}'"
            record = record[:match.start(1)] + ",".join(values) + record[match.end(1):]
        source = source[:spectrum.match.start()] + record + source[spectrum.match.end():]
    Path(path).write_bytes(gzip.compress(source.encode("latin1"), mtime=0))

def exafs(spectrum, mu, edge, edge_step=None):
    from larch import Group
    from larch.xafs import autobk, pre_edge

    energy = spectrum.energy + spectrum.shift
    def number(key, fallback):
        return float(spectrum.settings.get("bkg_" + key) or fallback)

    group = Group()
    settings = dict(pre1=max(energy[0] - edge, -100), pre2=-25,
                    norm1=100, norm2=min(energy[-1] - edge, 500))
    pre_edge(energy, mu, group=group, e0=edge, **settings)
    step = group.edge_step if edge_step is None else edge_step
    if not np.isfinite(step) or step <= 0:
        raise ValueError(f"{spectrum.label} has no positive normalization step.")
    autobk(energy, mu, group=group, e0=edge, edge_step=step,
           rbkg=number("rbkg", 1), kmin=0, kweight=2,
           kmax=np.sqrt((energy[-1] - edge) / 3.80998212))
    return group.k, group.chi, step
