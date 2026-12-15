# %% [markdown]
# # ClimX: a physics-guided analog emulator of NorESM2-MM climate extremes
#
# Predicts the 15 annual climate-extreme indices of the ClimX challenge for the unseen SSP2-4.5 scenario
# (2015-2100, 192 x 288 grid), using only that scenario's forcings.
#
# **Idea.** Every year that NorESM2-MM actually simulated (historical 1961-2014, SSP1-2.6, SSP3-7.0, SSP5-8.5) is a
# physically consistent sample of daily weather at a known global warming level. For each target year we draw such
# "analog" years at a similar forced warming level, shift their daily temperatures cell by cell to the target's warming,
# compute the 15 indices on each shifted analog, and average the indices over 1,000 draws.
#
# Pipeline:
# 1. **Global warming of the target** — ridge regression of global-mean temperature (GMST) on log(CO2) with an 8-year
#    ocean memory, fitted on historical + the 3 training scenarios.
# 2. **Forced warming level of every simulated year** — polynomial fit of each run's GMST (no weather noise).
# 3. **Analog draws** — Student-t kernel on the difference of warming levels (σ = 1 K for temperature, 0.5 K for rain;
#    temperature and rain halves are drawn independently because no index mixes them).
# 4. **Temperature shift** — per cell and month: slope d(T)/d(GMST) × 0.9, plus per-quantile slopes and a variance term
#    that follows warming ("small gains"), plus a local-aerosol correction (smoothed SO2 and black-carbon emissions).
# 5. **Indices** — the 15 indices are computed on each daily shifted analog, then averaged without weights.
#
# **Kaggle runtime (12 h limit).** The full-resolution preparation (reference cache, percentile thresholds and monthly
# statistics of the 3 training scenarios, ~5 h) and the emulation (~9.5 h with 1,000 realizations) do not fit in one
# session. Run the notebook twice:
# 1. `PREPARE_ONLY = True` → writes `fullres_cache/` and `fullres_stats_v9_*.npz` to `/kaggle/working`;
# 2. add that output as an input, set `PREPARE_ONLY = False` → writes `submission.parquet`.
#
# Settings: Accelerator = None, Internet = On, Kaggle secret `HF_TOKEN` (Hugging Face) recommended.

# %% Setup and configuration
import os, glob, time, shutil, zlib, base64, gc, json, warnings
import multiprocessing as mp
import numpy as np, pandas as pd, xarray as xr, h5py
warnings.filterwarnings('ignore')

PREPARE_ONLY = False           # True: build the full-resolution inputs (cache, thresholds, monthly stats) and stop

ON_KAGGLE   = os.path.isdir('/kaggle/working')
OUT_DIR     = '/kaggle/working' if ON_KAGGLE else '.'
LITE_DIR    = None             # None = search /kaggle/input, else download the lite data from Hugging Face
FULL_DIR    = None             # extra folder searched for full-resolution .nc files
CACHE_DIR   = None             # full-resolution reference cache; None = reuse one under /kaggle/input, else build it
WORK_DIR    = '/tmp/climx'     # scratch space for raw downloads (~35 GB per file)
DELETE_RAW  = True             # delete downloaded raw files once used
N_WORKERS   = min(4, os.cpu_count() or 1)
HF_REPO     = 'isp-uv-es/ClimX'

REF_YEARS   = np.arange(1961, 2015)     # historical years available as analogs (full-resolution cache)
BASE_PERIOD = (1961, 1990)              # base period of the percentile thresholds (WSDI, CSDI, R95p), as in the official code
FULL_VARS   = ['tas', 'tasmax', 'tasmin', 'pr']
TEMPS       = ['tas', 'tasmax', 'tasmin']
SCENARIOS   = ['ssp126', 'ssp370', 'ssp585']
INDEX_COLS  = ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL', 'Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']

# Emulator settings (each one chosen on held-out scenarios, see README)
SIG_T        = 1.0     # analog kernel width for the temperature half (K of forced warming)
SIG_P        = 0.5     # analog kernel width for the rain half (K)
KERNEL       = 'student'
GMST_TAU     = 8.0     # ocean memory (years) of the GMST model
GMST_RIDGE   = 1e-2    # ridge penalty of the GMST model (× number of years)
SLOPE_SCALE  = 0.9     # shrinkage of the per-cell warming slopes
F_SAME       = {'T': {2015: 0.34, 2016: 0.28}, 'P': {2015: 0.26}}   # share of 2015-2016 draws taken from the same year of the SSPs
AER_LAM      = 3.0     # ridge penalty of the local-aerosol correction
L_SMOOTH_KM  = 1500.0  # smoothing length of the aerosol emission maps
QDM_Q        = (0.1, 0.5, 0.9)   # daily quantiles tracked in the monthly statistics
N_LAND       = 1000    # realizations per year on scored (land) cells
N_ALL        = 1       # realizations per year elsewhere (ocean cells are not scored)
SEED         = 2026

try:   # Hugging Face token (Kaggle: Add-ons -> Secrets -> HF_TOKEN); anonymous downloads are often rate-limited (HTTP 429)
    from kaggle_secrets import UserSecretsClient
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    print('HF_TOKEN loaded')
except Exception as e:
    print('No HF_TOKEN (anonymous downloads):', type(e).__name__)

# %% Lite data: forcings and coarse temperatures (12 x 18 grid)
def locate_lite():
    """Directory with the ClimX lite .nc files, downloading them if none is found."""
    for r in ([LITE_DIR] if LITE_DIR else ['/kaggle/input', '.', './data']):
        if r and os.path.isdir(r):
            fs = glob.glob(os.path.join(r, '**', '*subsampled_16_test_forcings_ssp245*.nc'), recursive=True)
            if fs: return os.path.dirname(fs[0])
    import urllib.request
    dst = './climx_lite'; os.makedirs(dst, exist_ok=True)
    base = f'https://huggingface.co/datasets/{HF_REPO}/resolve/main/lite/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_'
    for f in ['hist_train_1850_1931', 'hist_train_1932_2014', 'train_ssp126', 'train_ssp370', 'train_ssp585', 'test_forcings_ssp245']:
        p = os.path.join(dst, f'NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_{f}.nc')
        if not os.path.exists(p):
            print('downloading', f); urllib.request.urlretrieve(base + f + '.nc', p)
    return dst

root = locate_lite()
fs = sorted(glob.glob(os.path.join(root, '*.nc')))
hist_paths  = [f for f in fs if 'hist_train' in f]
train_paths = {s: [f for f in fs if f.endswith(f'train_{s}.nc')][0] for s in SCENARIOS}
test_path   = [f for f in fs if 'test_forcings_ssp245' in f][0]
print(root)

MONTH_START = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])
MSTART = np.r_[0, np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])]
MID = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])          # mid-month day of year
MOD = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])   # day of year -> month

def _attr(a):
    return a.decode() if isinstance(a, bytes) else str(a)

def noleap_decode(units, values):
    """Decode CF time values on the noleap calendar into (year, day of year 0..364), without cftime."""
    unit, ref = _attr(units).split(' since ')
    date, clock = (ref.split(' ') + ['00:00:00'])[:2]
    y, m, d = (int(x) for x in date.split('-'))
    hh, mm, ss = (float(x) for x in clock.split(':'))
    scale = {'days': 1.0, 'hours': 1 / 24, 'minutes': 1 / 1440, 'seconds': 1 / 86400}[unit.strip()]
    days = y * 365 + MONTH_START[m - 1] + (d - 1) + (hh + mm / 60 + ss / 3600) / 24 + np.asarray(values) * scale
    days = np.floor(days + 1e-6).astype(np.int64)
    return days // 365, days % 365

def noleap_year_doy(var):
    return noleap_decode(var.attrs['units'], var.values)

def load_scenario(paths, with_tas=True):
    """One lite scenario: daily tas (for GMST), calendar and annual CO2."""
    paths = paths if isinstance(paths, list) else [paths]
    dss = [xr.open_dataset(p, decode_times=False).isel(forcing_scenario=0) for p in paths]
    ds = dss[0]                                          # forcings are identical across split files
    D = {'lat': ds.lat.values, 'lon': ds.lon.values}
    yd = [noleap_year_doy(x['time']) for x in dss]
    D['year'] = np.concatenate([a for a, _ in yd]); D['doy'] = np.concatenate([b for _, b in yd])
    order = np.argsort(D['year'] * 365 + D['doy'], kind='stable'); D['year'], D['doy'] = D['year'][order], D['doy'][order]
    if with_tas: D['tas'] = np.concatenate([x['tas'].values for x in dss]).astype(np.float32)[order]
    yrs, _ = noleap_year_doy(ds['time_year'])
    D['F'] = {'year': yrs, 'CO2_LBC': ds['CO2_LBC'].values.astype(np.float64)}
    return D

t0 = time.time()
H  = load_scenario(hist_paths)
SS = {s: load_scenario(p) for s, p in train_paths.items()}
TE = load_scenario(test_path, with_tas=False)
for n, D in [('hist', H)] + list(SS.items()) + [('ssp245', TE)]:     # calendar sanity check
    nd = np.bincount(D['year'] - D['year'][0])
    assert np.all(nd[:-1] == 365) and nd[-1] <= 365 and np.all(np.diff(D['F']['year']) == 1), n
print(f'lite data loaded in {time.time()-t0:.1f}s | hist {H["year"][0]}-{H["year"][-1]}, test {TE["year"][0]}-{TE["year"][-1]}')

# %% Full-resolution reference data (192 x 288): download, compact cache, percentile thresholds
CODEC = {'tas': ('int16', 273.15, 0.01), 'tasmax': ('int16', 273.15, 0.01), 'tasmin': ('int16', 273.15, 0.01),
         'pr': ('float16', 0.0, 1 / 86400)}          # stored = (x - offset) / scale

def encode(v, x):
    dt, o, s = CODEC[v]; y = (np.asarray(x, np.float64) - o) / s
    return np.clip(np.round(y), -32768, 32767).astype(dt) if dt == 'int16' else y.astype(dt)

def decode(v, y):
    dt, o, s = CODEC[v]
    return y.astype(np.float32) * np.float32(s) + np.float32(o)

def find_file(pattern, exclude='subsampled'):
    """First full-resolution file matching pattern under FULL_DIR, WORK_DIR or /kaggle/input."""
    for r in [FULL_DIR, WORK_DIR, '/kaggle/input']:
        if r and os.path.isdir(r):
            hits = [f for f in glob.glob(os.path.join(r, '**', pattern), recursive=True) if exclude not in f]
            if hits: return hits[0]
    return None

def hf_download_full(name):
    """Download one full-resolution ClimX file from Hugging Face into WORK_DIR, retrying on rate limits."""
    os.makedirs(WORK_DIR, exist_ok=True)
    print(f'downloading full/{name} ({shutil.disk_usage(WORK_DIR).free / 1e9:.0f} GB free) ...')
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    for attempt in range(6):
        try:
            p = hf_hub_download(HF_REPO, f'full/NorESM2-MM_r1i1p1f1_with_forcing_{name}.nc', repo_type='dataset', local_dir=WORK_DIR)
            break
        except Exception as e:
            if attempt == 5: raise
            wait = 60 * 2 ** attempt if attempt < 4 else 900
            print(f'  download failed ({type(e).__name__}) -> retry in {wait // 60} min'); time.sleep(wait)
    print(f'  done in {(time.time()-t0)/60:.1f} min')
    return p

def cache_ready(d):
    return d is not None and os.path.exists(os.path.join(d, 'meta.npz')) and \
        all(os.path.exists(os.path.join(d, f'{v}.npy')) for v in FULL_VARS)

def build_cache(nc_path, cache_dir, years):
    """Convert the full-resolution historical file into int16/float16 memory maps for the given years."""
    os.makedirs(cache_dir, exist_ok=True)
    with h5py.File(nc_path, 'r') as h:
        yr, doy = noleap_decode(h['time'].attrs['units'], h['time'][:])
        sel = np.where(np.isin(yr, years))[0]; i0, i1 = int(sel[0]), int(sel[-1]) + 1
        lat, lon = h['lat'][:], h['lon'][:]
        for v in FULL_VARS:
            dst = os.path.join(cache_dir, f'{v}.npy')
            if os.path.exists(dst): continue
            tmp = dst + '.part.npy'
            mm = np.lib.format.open_memmap(tmp, mode='w+', dtype=CODEC[v][0], shape=(i1 - i0, len(lat), len(lon)))
            for s in range(i0, i1, 365):
                e = min(s + 365, i1); mm[s - i0:e - i0] = encode(v, h[v][0, s:e])
            mm.flush(); del mm; os.replace(tmp, dst)
    np.savez(os.path.join(cache_dir, 'meta.npz'), year=yr[i0:i1], doy=doy[i0:i1], lat=lat, lon=lon)

def setup_cache():
    if cache_ready(CACHE_DIR): return CACHE_DIR
    found = [d for d in (os.path.dirname(p) for p in glob.glob('/kaggle/input/**/fullres_cache/meta.npz', recursive=True)) if cache_ready(d)]
    if found: return found[0]
    cache_dir = CACHE_DIR or os.path.join(OUT_DIR, 'fullres_cache')
    if cache_ready(cache_dir): return cache_dir
    nc = find_file('*with_forcing_hist_train_1932_2014.nc'); downloaded = nc is None
    if downloaded: nc = hf_download_full('hist_train_1932_2014')
    build_cache(nc, cache_dir, np.arange(min(REF_YEARS.min(), BASE_PERIOD[0]), REF_YEARS.max() + 1))
    if downloaded and DELETE_RAW: os.remove(nc)
    return cache_dir

t0 = time.time()
CACHE = setup_cache()
meta = np.load(os.path.join(CACHE, 'meta.npz'))
R = {v: np.load(os.path.join(CACHE, f'{v}.npy'), mmap_mode='r') for v in FULL_VARS}
R_YEAR, R_DOY, FLAT, FLON = meta['year'], meta['doy'], meta['lat'], meta['lon']
REF_ROWS = {int(y): (int(np.argmax(R_YEAR == y)), int((R_YEAR == y).sum())) for y in np.unique(R_YEAR)}
assert set(REF_YEARS) <= set(REF_ROWS)
print(f'cache {CACHE}: {R_YEAR[0]}-{R_YEAR[-1]}, grid {len(FLAT)}x{len(FLON)} ({time.time()-t0:.0f}s)')

def _doy_windows(doy, window=5):
    """Windows of xclim.percentile_doy: days t-2..t+2 around each day t of the base period."""
    h = window // 2; n = len(doy); out = []
    for d in range(365):
        c = np.where(doy == d)[0][:, None] + np.arange(-h, h + 1)[None]
        out.append(np.sort(c[(c >= 0) & (c < n)]))
    return out

def percentile_doy_cache(v, q, mult=1.0, window=5):
    """Day-of-year percentile thresholds over the base period, from the full-resolution cache."""
    sel = np.where((R_YEAR >= BASE_PERIOD[0]) & (R_YEAR <= BASE_PERIOD[1]))[0]
    xb = np.asarray(R[v][sel[0]:sel[-1] + 1]); out = np.empty((365,) + xb.shape[1:], np.float32)
    for d, idx in enumerate(_doy_windows(R_DOY[sel], window)):
        out[d] = np.quantile(decode(v, xb[idx]) * mult, q / 100, axis=0, method='median_unbiased')
    return out

t0 = time.time(); thr_path = os.path.join(OUT_DIR, 'fullres_thresholds_v12.npz')
thr_src = [p for p in [os.path.join(CACHE, 'thresholds_v12.npz'), thr_path] if os.path.exists(p)]
if thr_src:
    thr = dict(np.load(thr_src[0]))
else:
    thr = {'tx90': percentile_doy_cache('tasmax', 90), 'tn10': percentile_doy_cache('tasmin', 10),
           'pr95': percentile_doy_cache('pr', 95, mult=86400.0)}
    try: np.savez(os.path.join(CACHE, 'thresholds_v12.npz'), **thr)
    except OSError: np.savez(thr_path, **thr)              # the cache may live in a read-only input
print(f'thresholds ready: {thr["tx90"].shape} ({time.time()-t0:.0f}s)')

# %% The 15 climate-extreme indices (definitions of the official xclim code)
K0 = 273.15

def _runs_max(mask):
    """Length of the longest run of True values along time."""
    cur = np.zeros(mask.shape[1:], np.int32); best = cur.copy()
    for t in range(mask.shape[0]):
        cur = np.where(mask[t], cur + 1, 0); best = np.maximum(best, cur)
    return best

def _windowed_run_count(mask, w):
    """Number of days belonging to runs of at least w days."""
    cur = np.zeros(mask.shape[1:], np.int32); tot = np.zeros_like(cur)
    for t in range(mask.shape[0]):
        nxt = np.where(mask[t], cur + 1, 0)
        tot += np.where((cur >= w) & (nxt == 0), cur, 0); cur = nxt
    return tot + np.where(cur >= w, cur, 0)

def _gsl(tas, mid=181, w=6):
    """Growing season length (xclim): start = first 6-day run with tas >= 5 °C starting before 1 July;
    end = first 6-day run with tas < 5 °C from 1 July; no end -> end of year."""
    T = tas.shape[0]; warm = tas >= K0 + 5
    def run_starts(m, lo, hi):
        res = np.full(m.shape[1:], -1, np.int32); cur = np.zeros(m.shape[1:], np.int32)
        for t in range(lo, T):
            cur = np.where(m[t], cur + 1, 0); st = t - w + 1
            res = np.where((cur == w) & (res < 0) & (st < hi), st, res)
        return res
    s = run_starts(warm, 0, mid); e = run_starts(~warm, mid, T)
    e = np.where(e < 0, T, e)
    return np.where(s < 0, 0, e - s)

def compute_year_part(tx, tn, tg, pr, thr, prev_tail=None, part='T'):
    """Indices of one year: the 9 temperature indices (part 'T') or the 6 rain indices (part 'P', pr in mm/day).
    prev_tail holds the last 4 days of rain of the previous year (Rx5day spans the year boundary)."""
    o = {}
    if part == 'T':
        D = tx.shape[0]
        o['TXx'] = tx.max(0); o['TNn'] = tn.min(0)
        o['SU'] = (tx > K0 + 25).sum(0); o['TR'] = (tn > K0 + 20).sum(0)
        o['FD'] = (tn < K0).sum(0);      o['ID'] = (tx < K0).sum(0)
        o['WSDI'] = _windowed_run_count(tx > thr['tx90'][:D], 6)
        o['CSDI'] = _windowed_run_count(tn < thr['tn10'][:D], 6)
        o['GSL'] = _gsl(tg)
    else:
        D = pr.shape[0]
        p = pr if prev_tail is None else np.concatenate([prev_tail, pr], 0)
        cs = np.cumsum(np.concatenate([np.zeros((1,) + p.shape[1:]), p], 0), 0)
        o['Rx5day'] = (cs[5:] - cs[:-5]).max(0)
        o['CDD'] = _runs_max(pr < 1); o['CWD'] = _runs_max(pr > 1)
        o['R95p'] = np.where(pr > thr['pr95'][:D], pr, 0).sum(0)
        o['R10mm'] = (pr >= 10).sum(0)
        wet = pr >= 1; n = wet.sum(0)
        o['SDII'] = np.where(n > 0, np.where(wet, pr, 0).sum(0) / np.maximum(n, 1), 0)
    return {k: np.asarray(v, np.float32) for k, v in o.items()}

# %% Full-resolution monthly statistics of every simulated year (means, standard deviations, quantiles)
SD_STAT_VARS = TEMPS

def month_stats(x, want_q=False):
    """Daily field of one year (nd, lat, lon) -> monthly means and standard deviations (12, lat, lon) and, if want_q,
    deviations of the QDM_Q daily quantiles from the monthly mean (nq, 12, lat, lon)."""
    nd = x.shape[0]; starts = MSTART[MSTART < nd]; cnt = np.diff(np.r_[starts, nd])
    m = np.add.reduceat(x, starts, axis=0) / cnt[:, None, None]
    dev = x - np.repeat(m, cnt, axis=0)
    sd = np.sqrt(np.add.reduceat(dev * dev, starts, axis=0) / cnt[:, None, None])
    q = None
    if want_q:
        q = np.zeros((len(QDM_Q), len(starts)) + x.shape[1:], np.float32)
        for k, (a, n) in enumerate(zip(starts, cnt)):
            srt = np.sort(dev[a:a + n], axis=0)
            for j, qq in enumerate(QDM_Q):
                pos = qq * (n - 1); lo = int(np.floor(pos)); hi = min(lo + 1, n - 1); f = pos - lo
                q[j, k] = srt[lo] * (1 - f) + srt[hi] * f
    return m.astype(np.float32), sd.astype(np.float32), q

def _new_stats(years, shape):
    st = {'years': np.asarray(years)}
    for v in FULL_VARS: st[v] = np.zeros((len(years), 12) + shape, np.float32)
    for v in SD_STAT_VARS:
        st[v + '_sd'] = np.zeros((len(years), 12) + shape, np.float32)
        st[v + '_q'] = np.zeros((len(years), len(QDM_Q), 12) + shape, np.float16)
    return st

def _put(st, i, v, x):
    m, sd, q = month_stats(x, want_q=v in SD_STAT_VARS)
    st[v][i] = m
    if v in SD_STAT_VARS: st[v + '_sd'][i] = sd; st[v + '_q'][i] = q.astype(np.float16)

def _save_stats(name, st):
    enc = {'years': st['years'], 'pr': st['pr'].astype(np.float32)}
    for v in SD_STAT_VARS:
        enc[v] = encode(v, st[v]); enc[v + '_sd'] = st[v + '_sd'].astype(np.float16); enc[v + '_q'] = st[v + '_q']
    path = os.path.join(OUT_DIR, f'fullres_stats_v9_{name}.npz'); np.savez(path, **enc)
    print(f'  saved {path} ({os.path.getsize(path)/1e9:.2f} GB)')

def _load_stats(path):
    d = np.load(path); st = {'years': d['years'], 'pr': d['pr'].astype(np.float32)}
    for v in SD_STAT_VARS:
        st[v] = decode(v, d[v]); st[v + '_sd'] = d[v + '_sd'].astype(np.float32); st[v + '_q'] = d[v + '_q']
    return st

def _find_stats(name):
    hits = glob.glob(f'/kaggle/input/**/fullres_stats_v9_{name}.npz', recursive=True)
    hits += [p for p in [os.path.join(OUT_DIR, f'fullres_stats_v9_{name}.npz')] if os.path.exists(p)]
    return hits[0] if hits else None

def hist_stats_from_cache():
    years = sorted(int(y) for y in REF_YEARS)
    st = _new_stats(years, (len(FLAT), len(FLON)))
    for i, y in enumerate(years):
        s0, n = REF_ROWS[y]
        for v in FULL_VARS: _put(st, i, v, decode(v, R[v][s0:s0 + n]))
    return st

def scenario_stats_from_nc(nc):
    with h5py.File(nc, 'r') as h:
        yr, _ = noleap_decode(h['time'].attrs['units'], h['time'][:])
        years = np.unique(yr); st = _new_stats(years, h['tas'].shape[-2:])
        for i, y in enumerate(years):
            s = np.where(yr == y)[0]; sl = slice(s[0], s[-1] + 1)
            for v in FULL_VARS: _put(st, i, v, np.asarray(h[v][0, sl], np.float32))
    return st

def ensure_stats():
    """Monthly statistics of the historical years (from the cache) and of the 3 training scenarios (downloaded once)."""
    t0 = time.time()
    if not _find_stats('hist'): _save_stats('hist', hist_stats_from_cache())
    print(f'historical statistics ready ({time.time()-t0:.0f}s)')
    for s in SCENARIOS:
        if _find_stats(s): continue
        t0 = time.time(); nc = find_file(f'*with_forcing_train_{s}.nc'); downloaded = nc is None
        if downloaded: nc = hf_download_full(f'train_{s}')
        _save_stats(s, scenario_stats_from_nc(nc))
        if downloaded and DELETE_RAW: os.remove(nc)
        print(f'{s} statistics ready ({(time.time()-t0)/60:.1f} min)'); gc.collect()

ensure_stats()
if PREPARE_ONLY:
    raise SystemExit('Preparation done: add this notebook output as an input and run again with PREPARE_ONLY = False.')
STATS = {n: _load_stats(_find_stats(n)) for n in ['hist'] + SCENARIOS}

# %% Global warming: GMST of each simulated year, forced warming levels, GMST model for the target scenario
def gmst(D):
    """Annual area-weighted global mean of tas (lite grid)."""
    w = np.cos(np.deg2rad(D['lat']))[:, None] * np.ones((1, len(D['lon']))); w /= w.sum()
    g = (D['tas'] * w).sum((1, 2)); uy = np.unique(D['year'])
    return uy, np.array([g[D['year'] == y].mean() for y in uy])

def concat_F(A, B): return {k: np.concatenate([A[k], B[k]]) for k in A}

# Full-resolution GMST: the true 192 x 288 mean where monthly statistics exist (1961-2100), otherwise the lite GMST
# converted with a linear calibration fitted on the common years (historical 1850-1960 only).
_wf = np.cos(np.deg2rad(FLAT))[:, None] * np.ones((1, len(FLON))); _wf /= _wf.sum()
_dm = np.diff(np.r_[MONTH_START, 365]).astype(np.float64); _dm /= _dm.sum()
GFULL = {}
for n, D in [('hist', H)] + [(s, SS[s]) for s in SCENARIOS]:
    for i, y in enumerate(STATS[n]['years']):
        GFULL[(n, int(y))] = float(np.tensordot(_dm, (STATS[n]['tas'][i] * _wf).sum((1, 2)), 1))
gl, gf = [], []
for n, D in [('hist', H)] + [(s, SS[s]) for s in SCENARIOS]:
    ys_l, g_l = gmst(D); pos = {int(y): i for i, y in enumerate(ys_l)}
    for y in STATS[n]['years']:
        if int(y) in pos: gl.append(g_l[pos[int(y)]]); gf.append(GFULL[(n, int(y))])
gl, gf = np.array(gl), np.array(gf); b_ = np.polyfit(gl, gf, 1)
GMAP = (float(b_[1]), float(b_[0]))
if not (0.8 <= GMAP[1] <= 1.25) or np.std(gf - (GMAP[0] + GMAP[1] * gl)) > 0.15:   # guard against a doubtful calibration
    GMAP = (float(np.mean(gf - gl)), 1.0)
print(f'GMST full resolution = {GMAP[0]:+.3f} + {GMAP[1]:.4f} x GMST lite ({len(gl)} years, residual SD {np.std(gf - (GMAP[0] + GMAP[1] * gl)):.3f} K)')

def _dname(D):
    if D is H: return 'hist'
    return next((s for s in SS if SS[s] is D), None)

def gmst_full(D):
    ys, g = gmst(D); n = _dname(D); out = GMAP[0] + GMAP[1] * g
    if n is not None: out = np.array([GFULL.get((n, int(y)), o) for y, o in zip(ys, out)])
    return ys, out

def _poly(y, deg):
    x = np.linspace(-1, 1, len(y)); return np.polyval(np.polyfit(x, y, deg), x)

def _cpoly(h_years, h_fit, s_years, s_raw, deg=3):
    """Scenario polynomial constrained to join the smoothed historical curve in 2014 (value and slope)."""
    y0 = h_fit[-1]; d0 = h_fit[-1] - h_fit[-2]; x = s_years - h_years[-1]
    A = np.stack([x ** k for k in range(2, deg + 1)], 1); c = np.linalg.lstsq(A, s_raw - y0 - d0 * x, rcond=None)[0]
    return y0 + d0 * x + A @ c

hy, _ = gmst(H)
def forced_levels():
    """{(source, year): forced warming level}: each run's GMST smoothed by a polynomial (degree 6 for the historical
    run, degree 3 for each SSP joined to it in 2014), which removes weather noise."""
    out = {}; gh = _poly(gmst_full(H)[1], 6)
    for y, g in zip(hy, gh): out[('hist', int(y))] = float(g)
    for s in SS:
        ys, g = gmst_full(SS[s]); gp = _cpoly(np.asarray(hy), gh, np.asarray(ys), g)
        for y, v in zip(ys, gp): out[(s, int(y))] = float(v)
    return out
LEVEL = forced_levels()

def _ema_box(x, tau):
    a = 1.0 - np.exp(-1.0 / tau); out = np.empty_like(x, dtype=np.float64); acc = 0.0
    for i, v in enumerate(x): acc = acc + a * (v - acc); out[i] = acc
    return out

def _co2_feat(D):
    """log(CO2 / CO2 in 1850) with an exponential memory of GMST_TAU years, on the continuous historical (+ scenario) series."""
    if D is H: c = np.asarray(H['F']['CO2_LBC'], np.float64); return _ema_box(np.log(c / c[0]), GMST_TAU)
    c = np.asarray(concat_F(H['F'], D['F'])['CO2_LBC'], np.float64)
    return _ema_box(np.log(c / c[0]), GMST_TAU)[len(H['F']['CO2_LBC']):]

class SimpleGmst:
    """GMST = a + b * EMA(log CO2), ridge-penalized slope, free intercept."""
    def fit(self, Ds, gs):
        x = np.concatenate([_co2_feat(D) for D in Ds]); y = np.concatenate(gs); self.sc = x.std() + 1e-12
        Z = np.column_stack([np.ones_like(x), x / self.sc]); pen = GMST_RIDGE * len(x) * np.eye(2); pen[0, 0] = 0
        self.coef = np.linalg.solve(Z.T @ Z + pen, Z.T @ y); return self
    def predict(self, D):
        x = _co2_feat(D); return self.coef[0] + self.coef[1] * x / self.sc

for s_out in SCENARIOS:            # leave-one-scenario-out check of the GMST model
    tr_ = [x for x in SS if x != s_out]
    e_ = SimpleGmst().fit([H] + [SS[x] for x in tr_], [gmst_full(H)[1]] + [gmst_full(SS[x])[1] for x in tr_]).predict(SS[s_out]) - gmst_full(SS[s_out])[1]
    print(f'GMST model, {s_out} held out: RMSE {np.sqrt(np.mean(e_ ** 2)):.3f} K | bias {e_.mean():+.3f} K | bias 2081-2100 {e_[-20:].mean():+.3f} K')
G_test = SimpleGmst().fit([H] + [SS[x] for x in SS], [gmst_full(H)[1]] + [gmst_full(SS[x])[1] for x in SS]).predict(TE)
yt = np.unique(TE['year'])
for a, b in [(2015, 2024), (2041, 2060), (2081, 2100)]:
    print(f'SSP2-4.5 predicted GMST {a}-{b}: {G_test[(yt >= a) & (yt <= b)].mean():.2f} K')

# %% Temperature shift: per-cell warming slopes and "small gains" (per-quantile slopes, variance following warming)
def _daily_interp(mm):
    """Monthly values (12, ...) -> daily values (365, ...), linear between mid-months."""
    d = np.arange(365); x = np.concatenate([MID - 365, MID, MID + 365]); y = np.concatenate([mm, mm, mm], 0)
    j = np.searchsorted(x, d); t = ((d - x[j - 1]) / (x[j] - x[j - 1]))[(slice(None),) + (None,) * (mm.ndim - 1)]
    return y[j - 1] * (1 - t) + y[j] * t

def fit_slopes(scens):
    """Slope d(monthly temperature)/d(forced warming) per cell and month, regression on historical + scens,
    shrunk by SLOPE_SCALE and interpolated to daily values (365, lat, lon)."""
    rows = [(LEVEL[('hist', int(y))], 'hist', i) for i, y in enumerate(STATS['hist']['years'])]
    for s in scens: rows += [(LEVEL[(s, int(y))], s, i) for i, y in enumerate(STATS[s]['years'])]
    g = np.array([r[0] for r in rows]); w = (g - g.mean()) / ((g - g.mean()) ** 2).sum()
    out = {}
    for v in TEMPS:
        B = None
        for k, (_, nm, i) in enumerate(rows):
            y = STATS[nm][v][i].astype(np.float64)
            B = w[k] * y if B is None else B + w[k] * y
        out[v] = _daily_interp(SLOPE_SCALE * B.astype(np.float32)).astype(np.float32)
    return out

def prep_small_gains(scens):
    """Per cell and month, regressions on the forced warming level: slope of each daily quantile (minus the slope of the
    mean) and variance of the monthly means around the forced response (c0 + d * G)."""
    rows = [('hist', i, int(y)) for i, y in enumerate(STATS['hist']['years'])]
    for sc in scens: rows += [(sc, i, int(y)) for i, y in enumerate(STATS[sc]['years'])]
    L = np.array([LEVEL[(r[0], r[2])] for r in rows]); Lm = L.mean(); w = (L - Lm) / ((L - Lm) ** 2).sum()
    out = {}
    for v in TEMPS:
        Ym = sum(STATS[n][v][i].astype(np.float64) for n, i, _ in rows) / len(rows)
        b = sum(wk * STATS[n][v][i] for wk, (n, i, _) in zip(w, rows)); a = Ym - b * Lm
        dq = sum(wk * STATS[n][v + '_q'][i].astype(np.float32) for wk, (n, i, _) in zip(w, rows))
        r2 = [((STATS[n][v][i] - (a + b * Lk)) ** 2) for (n, i, _), Lk in zip(rows, L)]
        r2m = sum(r2) / len(r2); d = sum(wk * x for wk, x in zip(w, r2)); c0 = r2m - d * Lm; del r2
        out[v] = {k: np.asarray(x, np.float32) for k, x in dict(a=a, b=b, c0=c0, d=d, fl=0.05 * r2m, dq=dq).items()}
    return out

_EXC = {}   # per-process cache for the analog year being processed (the part of the shift that does not depend on the target)
def _analog_parts(key, v, base, E, sub, gp):
    """For one analog year: per-quantile slope of each day (dsl) and anomaly from the analog's forced level."""
    k = (key, v, id(E), base.shape)
    if k in _EXC: return _EXC[k]
    if any(kk[0] != key for kk in _EXC): _EXC.clear()
    nd = base.shape[0]; e = E[v]; pick = lambda x: x[..., sub[0], sub[1]]
    m, _, q = month_stats(base.reshape(nd, -1, 1), want_q=True)
    m = m.reshape((12,) + base.shape[1:]); q = q.reshape((3, 12) + base.shape[1:])
    dsl = np.empty_like(base); anom = np.empty_like(base); starts = np.r_[MSTART[MSTART < nd], nd]
    for i in range(len(starts) - 1):
        d0, d1 = starts[i], starts[i + 1]; x = base[d0:d1]
        q10, q50, q90 = (q[j, i] + m[i] for j in range(3))
        dq = pick(e['dq'][:, i]).astype(np.float32)
        lo_t = np.clip((x - q10) / np.maximum(q50 - q10, 1e-3), 0, 1)
        hi_t = np.clip((x - q50) / np.maximum(q90 - q50, 1e-3), 0, 1)
        dsl[d0:d1] = np.where(x < q50, dq[0] + lo_t * (dq[1] - dq[0]), dq[1] + hi_t * (dq[2] - dq[1]))
        anom[d0:d1] = x - (pick(e['a'][i]) + pick(e['b'][i]) * gp)
    _EXC[k] = (dsl.astype(np.float16), anom.astype(np.float16), starts)
    return _EXC[k]

def small_gains_shift(E, key, v, base, dg, gt, gp, sub):
    """Extra shift for one realization: per-quantile slope + rescaling of the anomalies with the forced variance."""
    dsl, anom, starts = _analog_parts(key, v, base, E, sub, gp); e = E[v]; pick = lambda x: x[..., sub[0], sub[1]]
    out = dg * dsl.astype(np.float32)
    for i in range(len(starts) - 1):
        d0, d1 = starts[i], starts[i + 1]
        c0, d, fl = pick(e['c0'][i]), pick(e['d'][i]), pick(e['fl'][i])
        kk = np.clip(np.sqrt(np.maximum(c0 + d * gt, fl) / np.maximum(c0 + d * gp, fl)), 0.67, 1.5)
        out[d0:d1] += (kk - 1.0) * anom[d0:d1].astype(np.float32)
    return out

SLOPES = fit_slopes(SCENARIOS)
GAINS = prep_small_gains(SCENARIOS)

# %% Local aerosols: smoothed SO2 and black-carbon emission maps, ridge correction of the residual forced response
def interp_matrix(src, dst, period=None):
    """Linear-interpolation weights (len(dst), len(src)); clamped at the ends, or periodic when period is set."""
    n = len(src); W = np.zeros((len(dst), n), np.float32)
    if period: ext, idx = np.r_[src[-1] - period, src, src[0] + period], np.r_[n - 1, np.arange(n), 0]
    else:      ext, idx = np.asarray(src, float), np.arange(n)
    for i, x in enumerate(np.clip(dst, ext[0], ext[-1])):
        j = int(np.clip(np.searchsorted(ext, x), 1, len(ext) - 1)); t = (x - ext[j - 1]) / (ext[j] - ext[j - 1])
        W[i, idx[j - 1]] += 1 - t; W[i, idx[j]] += t
    return W

A_LAT = interp_matrix(H['lat'], FLAT)
A_LON = interp_matrix(H['lon'], FLON, period=360.0).T.copy()
def to_full(x):
    """Bilinear interpolation (..., 12, 18) lite -> (..., 192, 288) full resolution."""
    return np.matmul(np.matmul(A_LAT, x.astype(np.float32)), A_LON)

_latc = np.repeat(H['lat'], len(H['lon'])); _lonc = np.tile(H['lon'], len(H['lat'])); _cwc = np.cos(np.deg2rad(_latc))
_la_, _lo_ = np.deg2rad(_latc), np.deg2rad(_lonc)
_cosd = np.clip(np.sin(_la_)[:, None] * np.sin(_la_)[None] + np.cos(_la_)[:, None] * np.cos(_la_)[None] * np.cos(_lo_[:, None] - _lo_[None]), -1, 1)
_KS = np.exp(-0.5 * (6371.0 * np.arccos(_cosd) / L_SMOOTH_KM) ** 2) * _cwc[None]; _KS /= _KS.sum(1, keepdims=True)

def _var_annual(paths, var):
    out = {}
    for p in (paths if isinstance(paths, list) else [paths]):
        ds = xr.open_dataset(p, decode_times=False).isel(forcing_scenario=0)
        myr, _ = noleap_year_doy(ds['time_month']); x = ds[var].values.astype(np.float64)
        for y in np.unique(myr):
            if int(y) not in out: out[int(y)] = x[myr == y].mean(0).ravel()
        ds.close()
    return out

AER_RAW = {}
for _n, _p in [('hist', hist_paths)] + [(s_, train_paths[s_]) for s_ in SCENARIOS] + [('ssp245', test_path)]:
    _so2 = _var_annual(_p, 'SO2'); _bc = _var_annual(_p, 'BC_AX'); _bn = _var_annual(_p, 'BC_N')
    AER_RAW[_n] = {y: (_KS @ _so2[y], _KS @ (_bc[y] + _bn[y])) for y in _so2}
_a = np.concatenate([np.concatenate([v[0] for v in AER_RAW[n].values()]) for n in AER_RAW]); AER_EPS_S = 0.05 * _a[_a > 0].mean()
_a = np.concatenate([np.concatenate([v[1] for v in AER_RAW[n].values()]) for n in AER_RAW]); AER_EPS_B = 0.05 * _a[_a > 0].mean(); del _a
ZF = {}   # (source, year) -> (2, 192, 288): log of the smoothed SO2 and black-carbon emissions
for _n, d_ in AER_RAW.items():
    for y_, (s2, bc) in d_.items():
        if _n == 'hist' or y_ >= 2015:
            zl = np.stack([np.log(s2 + AER_EPS_S), np.log(bc + AER_EPS_B)]).reshape(2, len(H['lat']), len(H['lon']))
            ZF[(_n, int(y_))] = to_full(zl).astype(np.float32)
def zf(name, y): return ZF[('hist', int(y)) if (name == 'hist' or y < 2015) else (name, int(y))]

def fit_aerosols(scens, lam=AER_LAM):
    """γ (2 features, month, cell) per variable: ridge regression of the forced response left after a + bG + cG²
    on the standardized local emission features."""
    rows = [('hist', i, int(y)) for i, y in enumerate(STATS['hist']['years'])] + [(n, i, int(y)) for n in scens for i, y in enumerate(STATS[n]['years'])]
    G = np.array([LEVEL[(n, y)] for n, _, y in rows]); X = np.column_stack([np.ones_like(G), G, G * G]); XtXi = np.linalg.inv(X.T @ X)
    Z = np.stack([zf(n, y) for n, _, y in rows]); zbar = Z.mean(0); zs = np.array([Z[:, f].std() for f in range(2)])
    Zt = (Z - zbar[None]) / zs[None, :, None, None]; del Z
    Q11 = (Zt[:, 0] ** 2).sum(0); Q22 = (Zt[:, 1] ** 2).sum(0); Q12 = (Zt[:, 0] * Zt[:, 1]).sum(0); n = len(rows)
    gam = {}
    for v in TEMPS + ['pr']:
        get = (lambda nm, i: STATS[nm][v][i].astype(np.float64)) if v != 'pr' else (lambda nm, i: np.log(np.maximum(STATS[nm]['pr'][i].astype(np.float64), 1e-12)))
        XtY = 0.0
        for r, (nm, i, _) in enumerate(rows): XtY = XtY + X[r][:, None, None, None] * get(nm, i)[None]
        B = np.tensordot(XtXi, XtY, (1, 0)); S1 = 0.0; S2 = 0.0
        for r, (nm, i, _) in enumerate(rows):
            R_ = get(nm, i) - np.tensordot(X[r], B, (0, 0))
            S1 = S1 + Zt[r, 0][None] * R_; S2 = S2 + Zt[r, 1][None] * R_
        g1 = S1 / (Q11 + lam * n)[None]; g2 = (S2 - g1 * Q12[None]) / (Q22 + lam * n)[None]
        gam[v] = np.stack([g1, g2]).astype(np.float32)
    return {'gam': gam, 'zs': zs.astype(np.float32)}

def aer_corr(A, v, tname, ty, key, sub, nd):
    """Daily correction (nd, cells): sum over features of γ_f (z_f target - z_f analog) / σ_f."""
    g = A['gam'][v][:, :, sub[0], sub[1]]
    d = np.stack([(zf(tname, ty)[f] - zf(key[0], key[1])[f])[sub[0], sub[1]] / A['zs'][f] for f in range(2)])
    return (g * d[:, None]).sum(0)[MOD[:nd]]

AERO = fit_aerosols(SCENARIOS)
STATS = None; gc.collect()
print(f'slopes, small gains and aerosol correction fitted | {len(ZF)} aerosol maps')

# %% Analog draws and the emulation pass over the full-resolution data
AR6_MASK_B64 = 'eNrt22t32kYQgOFdF13q1lWdJiqt2gaMpARc9///vDqOsSW02vvOjMS838VhnrNH4jDw9MRxHMdxHMeh9l/62Id92Id92Id92Id9rs1HzMU+ep8lCOH60BfC9qEuhO9DW4iCD2UhETsvH7pCIj2Q5XXX4iM8fWgKCZFcyOHCJ3EVPsLXh94pEiK5kOC0QGyhB2IKjuM4juNW3a/TGIV92Id92Id9Anp8/FcR+5x12EeLwz4GHRifX15ajs/jIPbR6cD4KIAWosM+Whz2MeiwjxaHfQw67KPFgfWpBi1EB9SHIpBB53QC8VEcoIo+zjcePB9noD9HNd9K7HNC9amI+5xOyD5VsE+T0OfEPhqd44mAT0XW54jiEwak8mmS+ByPVHwqVJ+jprMP0EeNOZ8q0KdZu0/FPkl9mr+GrdCnYh+9T8U+mgeYPdCMT7N+n4p99D5ViE+zBh/BPiE+VYhPcwU+FYbPV4tg7z93o34eFOLTrMXnjn0ceOL5NAv3UfOwz8jnjn1mun0ppU+zZJ9b9kH3aZbrc8s+NjzBPr+P++MiqzfzxTXBPrg8i/YR7IPN8+7z0yTiPoJ98HmW6gP1vdhCfQT70OBZpI9gHyo80XxqMB9Bxcf+RerngHyEWJpP/drYZ3tRJB+xVp9tFB9onbIsw3zqQXqfbQQfBJ4Qn3qcwWcb7IPB8wbk7FPXjj7bhfmUAT61KpOPAqjve6o+ZTkCcvCpZ1qVT1mOgcJ5PH16kj6lyUe4+9TOPj1Rn3KcwkfA+fTkfMpyCoTh09P0Kc0+wsunnvHpOq1PT8tnylP+eJGI7dO9EC3CJ5TH3ad7bTvD8wZEwSeY59Lnk7HuLfI+ZTiP+ORY180A9ZdA+D5FOE+QT6fmoeJTFEUwjwjhGQL1EyBsn6KYAkH7dHR9imIK5M4T6tOpeIa1c8HwjIA8eEQgT2fgwfd5F/LhWatPUUyAvHhEIE9n4EHyKYoJkB9PqM++N4TiUxQTIE8eEcSz3y/Ep0Dx2Yf4tJA8WZaPEwl8FDpqn8NzZp8Wkifz5PH32c/4HM5h+Sh5Mk8e4cmz36t9DsMMPi2MT5Zd+ojkPnulz2Ga1qeF48k8eS59Ppraa1L4HFpgoBmezJPnrY+WEfeZ4/E+P7g+bVqfLFP55AvyaYF4vJ9f2D5RgTbjZn1y9tH75MvxaVF8cgyfh9lggDYOPjkpHxggJ5+clM8DPZ+clA8A0MbRJ1+MT4vjk1PySQ60cffJKfk8EPTJKfkkBvLyySn5JAXa+PnYCr2O/8HUbxf9M9NnQ7tJWD52QB8sW6FPvgyfXWwea598GT47NB8LoHsCPjs0HzPQ/XPoPv5AN6p+cMjG53uYPr5CN4A+eqHUPrt4PMl8dETJfeaEnud100nqM0sE4KMW+j6yC09iHzURiI9K6H1sW570PgoiIJ+d/phY8YD4XBJB+UyEJtObdMB8RkJwPhdCN+6B+QyIIH1GQml95GvePmciWJ8dkI+M4fNCBOyzA/GR0gh0b9kafaQ0A12xj7Tpen0k+4TzWPv8jVUiH8k+MXjYh31CeK7TR7JPJJ5r9JHsE43n7GOxLMDA8dthROSRbgsVQi6ePjKpT2qjOEuwiDzSb29JwYWyTyykKL9fdfCRkD4BRnH/3WTtI8F9HI1Euix8JI6PDZIASe8jMX1mjAR8cz4S3WdgJHCLxiPFaovCs2KfEZJkH60R+3Acx3HX2P925cak'
AR6_MASK = (np.frombuffer(zlib.decompress(base64.b64decode(AR6_MASK_B64)), np.uint8).astype(np.int16) - 1).reshape(192, 288)
LAND = np.where(AR6_MASK >= 0)          # cells scored by the competition (AR6 land regions)
SAME_SRC = tuple(SCENARIOS)

def draw_analogs(G_targets, pool, n, sig_g, seed, years, fsame=None):
    """Systematic (stratified) sampling of n analogs per target year from the kernel weights on the warming difference:
    same expectation as random draws, much less sampling noise. In 2015-2016, a share fsame of the draws is taken from
    the same year of the SSPs, which all start from the same end-2014 state."""
    rng = np.random.default_rng(seed); keys = list(pool); PG = np.array([pool[k] for k in keys])
    out = []
    for i_, Gt in enumerate(G_targets):
        z2 = ((PG - Gt) / sig_g) ** 2
        lw = -0.5 * z2 if KERNEL == 'gauss' else -2.0 * np.log1p(z2 / 3.0)        # Student-t, 3 degrees of freedom
        w = np.exp(lw - lw.max()); w /= w.sum()
        y_ = int(years[i_])
        sk = [(s_, y_) for s_ in SAME_SRC if (s_, y_) in pool] if fsame else []
        n_same = int(round(fsame.get(y_, 0.0) * n)) if sk else 0
        m_ = n - n_same
        idx = np.minimum(np.searchsorted(np.cumsum(w), (np.arange(m_) + rng.random()) / max(m_, 1)), len(keys) - 1)
        out.append([keys[i] for i in idx] + [sk[j % len(sk)] for j in range(n_same)])
    return out

def _pad(x, nd):
    return x if x.shape[0] >= nd else np.concatenate([x, x[-(nd - x.shape[0]):]], 0)

POOL_DATA = POOL_PREV = POOL_KEY = None   # analog year being processed, shared with the worker processes by fork

def _an_job(job):
    """One distinct computation: target year ti of task, from the current analog year, temperature or rain half."""
    task, ti, gt, gp, nd, part = job; T = TASKS[task]; sub = T['sub']; dg = np.float32(gt - gp)
    if part == 'P':          # rain half: raw analog rain with the aerosol correction; Rx5day spans the year boundary
        pr = _pad(POOL_DATA['pr'][:, sub[0], sub[1]], nd)[:nd].astype(np.float32) * 86400.0
        pr = pr * np.clip(np.exp(aer_corr(AERO, 'pr', T['tname'], T['tyears'][ti], POOL_KEY, sub, nd)), 0.67, 1.5).astype(np.float32)
        prev = None if POOL_PREV is None else POOL_PREV[:, sub[0], sub[1]].astype(np.float32) * 86400.0
        return task, ti, part, compute_year_part(None, None, None, pr, T['thr'], prev, 'P')
    dd = {}
    for v in TEMPS:          # temperature half: slope shift + small gains + aerosol correction
        base = _pad(POOL_DATA[v][:, sub[0], sub[1]], nd)[:nd].astype(np.float32)
        dd[v] = base + dg * SLOPES[v][:nd, sub[0], sub[1]]
        dd[v] = dd[v] + small_gains_shift(GAINS, POOL_KEY, v, base, dg, gt, gp, sub)
        dd[v] = dd[v] + aer_corr(AERO, v, T['tname'], T['tyears'][ti], POOL_KEY, sub, nd)
    lo = np.minimum(dd['tasmin'], dd['tasmax']); hi = np.maximum(dd['tasmin'], dd['tasmax'])
    dd['tas'] = np.minimum(np.maximum(dd['tas'], lo), hi)
    return task, ti, part, compute_year_part(hi, lo, dd['tas'], None, T['thr'], None, 'T')

def run_jobs(jobs):
    if not jobs: return []
    if N_WORKERS <= 1 or len(jobs) == 1: return [_an_job(j) for j in jobs]
    with mp.get_context('fork').Pool(min(N_WORKERS, len(jobs))) as pool:
        return pool.map(_an_job, jobs, chunksize=1)

def hist_year_data(y):
    s0, n = REF_ROWS[y]; data = {v: decode(v, R[v][s0:s0 + n]) for v in FULL_VARS}
    pv = None
    if y - 1 in REF_ROWS: s1, n1 = REF_ROWS[y - 1]; pv = decode('pr', R['pr'][s1 + n1 - 4:s1 + n1])
    return data, pv

def run_phase(TASKS_, plan):
    """plan: list of (task, target GMST, target years, target days, n realizations, seed, pool).
    Each identical realization (same target year, analog year and half) is computed once and counted as many times as it
    is drawn: the result is still the unweighted mean of the n realizations. One pass over all analog years."""
    global TASKS
    TASKS = TASKS_; JOBS = {}
    for task, G_t, years, ref_days, n, seed, pool in plan:
        for part, sig, sd in (('T', SIG_T, seed), ('P', SIG_P, seed + 500)):
            for i, keys in enumerate(draw_analogs(G_t, pool, n, sig, sd, years, TASKS_[task]['fsame'].get(part))):
                nd = int((ref_days == years[i]).sum())
                for k in keys:
                    jb = (task, i, float(G_t[i]), float(pool[k]), nd, part); d_ = JOBS.setdefault(k, {}); d_[jb] = d_.get(jb, 0) + 1
    SUMS = {t: {q: np.zeros((TASKS_[t]['ny'],) + TASKS_[t]['shape']) for q in INDEX_COLS} for t in TASKS_}
    CNT = {(t, p): np.zeros(TASKS_[t]['ny']) for t in TASKS_ for p in ('T', 'P')}
    t_jobs = time.time()
    print(f'{len(JOBS)} analog years | {sum(len(js) for js in JOBS.values())} distinct computations '
          f'for {sum(c for js in JOBS.values() for c in js.values())} drawn realizations')
    def process(key, data, prev=None):
        global POOL_DATA, POOL_PREV, POOL_KEY
        jd = JOBS.get(key, {})
        if not jd: return
        jobs = list(jd); POOL_DATA, POOL_PREV, POOL_KEY = data, prev, key
        for jb, (task, ti, part, r) in zip(jobs, run_jobs(jobs)):
            c = jd[jb]
            for q, val in r.items(): SUMS[task][q][ti] += c * val
            CNT[(task, part)][ti] += c
        POOL_DATA = POOL_PREV = None
        if key[1] % 5 == 0: print(f'  {key[0]} {key[1]}: {len(jobs)} computations | {(time.time()-t_jobs)/60:.0f} min')
    for y in REF_YEARS:                         # historical analogs, from the cache
        key = ('hist', int(y))
        if key in JOBS:
            data, pv = hist_year_data(int(y)); process(key, data, pv); del data
    for s in SCENARIOS:                         # scenario analogs, streamed year by year from the raw files
        if not any(k[0] == s for k in JOBS): continue
        t0 = time.time(); nc = find_file(f'*with_forcing_train_{s}.nc'); downloaded = nc is None
        if downloaded: nc = hf_download_full(f'train_{s}')
        with h5py.File(nc, 'r') as h:
            yr, _ = noleap_decode(h['time'].attrs['units'], h['time'][:])
            for y in np.unique(yr):
                key = (s, int(y))
                if key not in JOBS: continue
                ii = np.where(yr == y)[0]; sl = slice(ii[0], ii[-1] + 1)
                d = {v: np.asarray(h[v][0, sl], np.float32) for v in FULL_VARS}
                jp = np.where(yr == y - 1)[0]
                if len(jp): pv = np.asarray(h['pr'][0, jp[-4]:jp[-1] + 1], np.float32)
                elif 2014 in REF_ROWS: s1, n1 = REF_ROWS[2014]; pv = decode('pr', R['pr'][s1 + n1 - 4:s1 + n1])
                else: pv = None
                process(key, d, pv); del d
        if downloaded and DELETE_RAW: os.remove(nc)
        gc.collect(); print(f'{s} done ({(time.time()-t0)/60:.1f} min)')
    for (t, p), c in CNT.items():
        assert np.all(c == TASKS_[t]['n']), (t, p, c)
    return {t: {q: SUMS[t][q] / TASKS_[t]['n'] for q in INDEX_COLS} for t in TASKS_}

full = (slice(None), slice(None)); lsub = (LAND[0], LAND[1])
common = {'fsame': F_SAME, 'tname': 'ssp245', 'tyears': [int(y) for y in yt], 'ny': len(yt)}
TF = {'fin':  {**common, 'sub': full, 'thr': thr, 'shape': (len(FLAT), len(FLON)), 'n': N_ALL},
      'land': {**common, 'sub': lsub, 'thr': {k: v[:, lsub[0], lsub[1]] for k, v in thr.items()}, 'shape': (len(LAND[0]),), 'n': N_LAND}}
pool = {k: g for k, g in LEVEL.items() if k[0] != 'hist' or k[1] in set(int(y) for y in REF_YEARS)}
print(f'analog pool: {len(pool)} simulated years | {N_LAND} realizations per year on land cells')
T_ALL = time.time()
PRED = run_phase(TF, [('fin', G_test, yt, TE['year'], N_ALL, SEED + 2, pool),
                      ('land', G_test, yt, TE['year'], N_LAND, SEED + 3, pool)])
idx_pred = {}
for q in INDEX_COLS:            # land cells from the 1,000-realization task, the rest from the single-realization task
    x = PRED['fin'][q].copy(); x[:, LAND[0], LAND[1]] = PRED['land'][q]
    idx_pred[q] = x.astype(np.float32)
print(f'emulation pass: {(time.time()-T_ALL)/60:.0f} min')

# %% Submission file
assert len(FLAT) == 192 and len(FLON) == 288
sub = pd.DataFrame({k: idx_pred[k].reshape(-1).astype(np.float32) for k in INDEX_COLS})
sub.insert(0, 'row_id', np.arange(len(sub), dtype=np.int64))
assert len(sub) == len(yt) * 192 * 288 and np.isfinite(sub[INDEX_COLS].to_numpy()).all()
path = f'{OUT_DIR}/submission.parquet'
sub.to_parquet(path, index=False, compression='zstd')
json.dump({'sigma_t': SIG_T, 'sigma_p': SIG_P, 'kernel': KERNEL, 'slope_scale': SLOPE_SCALE, 'gmap': GMAP,
           'n_land': N_LAND, 'n_other': N_ALL, 'seed': SEED}, open(os.path.join(OUT_DIR, 'run_config.json'), 'w'), indent=1)
print(sub.shape, f'{os.path.getsize(path)/1e6:.1f} MB ->', path)
