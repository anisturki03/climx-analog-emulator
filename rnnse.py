"""Region-wise normalized Nash-Sutcliffe efficiency (rnNSE), the ClimX leaderboard metric.

Re-implementation of the organizers' rnNSE used for the local validation runs: for each index and each grid cell,
NSE = 1 - MSE / Var(truth) over the years, normalized as NSE / (2 - NSE); averaged with cos(latitude) weights inside
each AR6 land region, then over regions, then over the 15 indices.
"""
import numpy as np

INDEX_COLS = ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL', 'Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']


def region_nnse(true, pred, lat, mask, eps=1e-6):
    """true, pred: {index: array (years, lat, lon)}; lat: latitudes; mask: AR6 region id per cell (-1 = not scored).
    Returns (score, {index: score})."""
    cw = np.cos(np.deg2rad(lat))[:, None] * np.ones(mask.shape)
    regions = np.unique(mask[mask >= 0]); per = {}
    for k in INDEX_COLS:
        gt, p = true[k].astype(np.float64), pred[k].astype(np.float64)
        var = gt.var(0); valid = var > eps
        r2 = 1 - ((gt - p) ** 2).mean(0) / np.maximum(var, eps); nn = r2 / (2 - r2)
        vals = [float((nn * cw)[(mask == rc) & valid].sum() / cw[(mask == rc) & valid].sum())
                for rc in regions if ((mask == rc) & valid).any()]
        per[k] = float(np.mean(vals))
    return float(np.mean(list(per.values()))), per
