"""Unit III: NumPy adstock, stride windows, ufunc.outer and Numba."""
import numpy as np

try:
    from numba import njit, vectorize, float64
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def decorate(func): return func
        return decorate
    def vectorize(*args, **kwargs):
        def decorate(func): return np.vectorize(func)
        return decorate

CHANNELS = ["tv", "search", "social", "display"]

def geometric_adstock(values, decay=0.5):
    """Current spend plus decayed effect of previous spend."""
    values = np.asarray(values, dtype=np.float64)
    return np.add.accumulate(values * (1.0 - decay)) if len(values) == 0 else _adstock_loop(values, decay)

@njit
def _adstock_loop(values, decay):
    result = np.zeros(len(values), dtype=np.float64)
    carry = 0.0
    for i in range(len(values)):
        carry = values[i] + decay * carry
        result[i] = carry
    return result

@vectorize([float64(float64, float64, float64)])
def hill_saturation(x, alpha, half_saturation):
    """Hill response curve: bounded response as spend increases."""
    if x <= 0:
        return 0.0
    return (x ** alpha) / ((x ** alpha) + (half_saturation ** alpha))

def rolling_windows(values, window=3):
    """Create a read-only overlapping view using NumPy stride tricks."""
    values = np.ascontiguousarray(values, dtype=np.float64)
    if len(values) < window:
        return np.empty((0, window), dtype=np.float64)
    shape = (values.size - window + 1, window)
    strides = (values.strides[0], values.strides[0])
    return np.lib.stride_tricks.as_strided(values, shape=shape, strides=strides, writeable=False)

def build_advanced_features(data):
    result = data.copy()
    decay = {"tv": 0.55, "search": 0.25, "social": 0.40, "display": 0.30}
    for channel in CHANNELS:
        source = f"{channel}_spend"
        result[f"{channel}_adstock"] = (
            result.groupby("region", sort=False)[source]
            .transform(lambda s: geometric_adstock(s.to_numpy(), decay[channel]))
        )
        result[f"{channel}_saturation"] = hill_saturation(
            result[f"{channel}_adstock"].to_numpy(),
            1.5, max(float(result[source].median()), 1.0)
        )
    # as_strided creates a zero-copy rolling view for a channel-spend example.
    tv_windows = rolling_windows(result["tv_spend"].to_numpy(), window=3)
    result["tv_3_period_average"] = np.nan
    if len(tv_windows):
        result.loc[2:, "tv_3_period_average"] = tv_windows.mean(axis=1)
    # ufunc.outer creates a pairwise channel synergy matrix.
    sample = result[[f"{c}_adstock" for c in CHANNELS]].to_numpy(dtype=float)
    synergy = np.multiply.outer(sample.mean(axis=0), sample.mean(axis=0))
    # accumulate demonstrates cumulative spend calculation.
    result["cumulative_total_spend"] = (
        result.groupby("region")["total_spend"].transform(lambda s: np.add.accumulate(s.to_numpy()))
    )
    return result, synergy

@njit
def budget_grid_search(total_budget, response_weights, step):
    """Simple constrained grid search; weights represent estimated channel response."""
    best_score = -1.0
    best = np.zeros(4, dtype=np.float64)
    n = int(total_budget // step)
    for a in range(n + 1):
        for b in range(n - a + 1):
            for c in range(n - a - b + 1):
                d = n - a - b - c
                allocation = np.array([a, b, c, d], dtype=np.float64) * step
                score = 0.0
                for i in range(4):
                    score += response_weights[i] * np.sqrt(allocation[i] + 1.0)
                if score > best_score:
                    best_score = score
                    best = allocation
    return best, best_score
