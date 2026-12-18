"""六库七过程物理模型。日步方程来自 Wenrui Yuan 的 Hydromoe-PBM（MIT，5511d09）。"""

import numpy as np
from numba import njit
from numba.extending import register_jitable

PARAM_NAMES = ('s_max', 's_wilt_frac', 'k_drain', 'lag_srf', 'lag_int', 'k_perc', 'lag_gw', 'beta_t', 'gamma_t', 't_snow_thresh', 't_snow_range', 'k_melt_day', 'k_melt_base', 's_can_max', 'delta_et')
PROCESS_OUTPUTS = dict(zip(
    ("F1", "F2", "F3", "F4", "F5", "F6", "F7"),
    ("direct_runoff", "e_soil", "groundwater_recharge", "q_surface", "q_interflow", "deep_percolation", "q_baseflow"),
))
STATE_NAMES = ("s_snow", "s_canopy", "s_soil", "s_surface", "s_gw_upper", "s_gw_lower")
OUTPUT_NAMES = STATE_NAMES + (
    "s_total", "p_snow", "p_rain", "snowmelt", "canopy_interception", "canopy_throughfall",
    "e_canopy", "e_soil", "et_total", "surface_generation", "soil_overflow", "infiltration",
    "groundwater_recharge", "q_surface", "q_interflow", "deep_percolation", "q_baseflow",
    "q_total", "balance_residual", "direct_runoff",
)
ZERO_STATE = (0., 0., 0., 0., 0., 0.)
Q_INDEX = OUTPUT_NAMES.index("q_total")


@register_jitable
def step(forcing, state, parameters, cover):
    p, t, pet, day = forcing
    snow, canopy, soil, surface, upper, lower = state
    (capacity, wilt_fraction, drain, lag_surface, lag_inter, percolation, lag_base,
     beta, gamma, snow_threshold, snow_range, melt_day, melt_base, canopy_depth,
     et_interval) = parameters

    # 降水相态和日度融雪受实际可用水量约束。
    partition = min(max((snow_threshold - t) / snow_range, 0.), 1.)
    melt_potential = max(t, 0.) * (day * melt_day + melt_base)
    p_snow = p * partition
    p_rain = p - p_snow
    snow_available = snow + p_snow
    melt = min(melt_potential, snow_available)
    snow = snow_available - melt

    canopy_capacity = canopy_depth * cover
    interception = p_rain * cover
    intercepted = canopy + interception
    wetness = min(intercepted / (canopy_capacity + (canopy_capacity == 0)), 1.)
    canopy_evap = min(pet * cover * wetness, intercepted)
    canopy = min(canopy_capacity, intercepted - canopy_evap)
    throughfall = intercepted - canopy_evap - canopy
    liquid = p_rain - interception + throughfall + melt

    # 按原过程先产流、入渗与补给，再扣除土壤蒸散。
    direct_runoff = liquid * (soil / capacity) ** beta
    potential_infiltration = liquid - direct_runoff
    infiltration = min(potential_infiltration, max(capacity - soil, 0.))
    overflow = potential_infiltration - infiltration
    surface_generation = direct_runoff + overflow
    soil = soil + infiltration
    recharge = soil * drain
    soil = soil - recharge
    wilt = capacity * wilt_fraction
    et_factor = min(max((soil - wilt) / ((capacity - wilt) * et_interval), 0.), 1.)
    soil_evap = min(soil, (pet - canopy_evap) * gamma * et_factor)
    soil = soil - soil_evap

    available_surface = surface + surface_generation
    q_surface = available_surface * (1. / (1. + lag_surface))
    surface = available_surface - q_surface
    available_upper = upper + recharge
    q_inter = available_upper / (1. + lag_inter)
    deep = min(available_upper * percolation, available_upper - q_inter)
    upper = available_upper - q_inter - deep
    available_lower = lower + deep
    q_base = available_lower * (1. / (1. + lag_base))
    lower = available_lower - q_base

    q = q_surface + q_inter + q_base
    et = canopy_evap + soil_evap
    total = snow + canopy + soil + surface + upper + lower
    residual = p - q - et - (total - sum(state))
    return (snow, canopy, soil, surface, upper, lower, total, p_snow, p_rain, melt,
            interception, throughfall, canopy_evap, soil_evap, et, surface_generation,
            overflow, infiltration, recharge, q_surface, q_inter, deep, q_base, q, residual, direct_runoff)


def _series(forcing, parameters, cover, state):
    result = np.empty((len(forcing), len(OUTPUT_NAMES)), dtype=np.float64)
    for day in range(len(forcing)):
        daily = step(forcing[day], state, parameters, cover)
        result[day] = daily
        state = daily[:6]
    return result


_series_numba = njit(cache=True)(_series)


def check_parameters(parameters):
    if parameters.shape != (len(PARAM_NAMES),) or not np.isfinite(parameters).all():
        raise ValueError("Expected a finite physical value for each parameter.")
    if np.any(parameters[[0, 7, 10, 14]] <= 0) or np.any(parameters[[2, 3, 4, 5, 6, 8, 11, 12, 13]] < 0):
        raise ValueError("Parameter values violate the physical domains.")
    if not (0 <= parameters[1] < 1 and parameters[2] <= 1 and parameters[5] <= 1 and parameters[14] <= 1):
        raise ValueError("Wilting fraction, drainage, percolation or ET interval is out of domain.")


def parameter_bounds(settings):
    if set(settings) != set(PARAM_NAMES):
        missing = sorted(set(PARAM_NAMES) - set(settings))
        extra = sorted(set(settings) - set(PARAM_NAMES))
        raise ValueError(f"Parameter bounds mismatch; missing={missing}, extra={extra}.")
    bounds = np.asarray([settings[name] for name in PARAM_NAMES], dtype=np.float64)
    if bounds.shape != (len(PARAM_NAMES), 2) or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Each parameter requires an ascending pair of bounds.")
    check_parameters(bounds[:, 0])
    check_parameters(bounds[:, 1])
    return bounds


def physical_population(unit, bounds):
    unit = np.asarray(unit, dtype=np.float64)
    if unit.ndim != 2 or unit.shape[1] != len(PARAM_NAMES) or not np.isfinite(unit).all():
        raise ValueError("Expected a finite population matrix in parameter order.")
    if np.any(unit < 0) or np.any(unit > 1):
        raise ValueError("Unit population must belong to [0, 1].")
    return bounds[:, 0] + unit * (bounds[:, 1] - bounds[:, 0])


def check_forcing(forcing):
    if forcing.ndim != 2 or forcing.shape[1] != 4 or len(forcing) == 0:
        raise ValueError("Expected nonempty [day, 4] forcing matrix in P, T, PET, daylight order")
    if (not np.isfinite(forcing).all() or np.any(forcing[:, (0, 2, 3)] < 0)
            or np.any(forcing[:, 3] > 1)):
        raise ValueError("Invalid forcing: check finite P, T, PET and daylight in [0,1]")


def simulate(forcing, parameters, cover, initial=ZERO_STATE, *, backend="numba"):
    """Return one row per day, with the first six columns reusable as initial state."""
    forcing = np.ascontiguousarray(forcing, dtype=np.float64)
    parameters = np.ascontiguousarray(parameters, dtype=np.float64)
    state = tuple(map(float, initial))
    check_forcing(forcing)
    check_parameters(parameters)
    if not 0 <= cover <= 1:
        raise ValueError("Canopy fraction must be in [0,1]")
    if (len(state) != 6 or not np.isfinite(state).all() or min(state) < 0
            or state[2] > parameters[0]):
        raise ValueError("Invalid six-store initial state")
    return {"numpy": _series, "numba": _series_numba}[backend](forcing, parameters, float(cover), state)


@njit(cache=True)
def population_loss(forcing, population, cover, obs, mask, denominator):
    scores = np.empty(len(population))
    for candidate in range(len(population)):
        state = ZERO_STATE
        sse = 0.
        for day in range(len(forcing)):
            result = step(forcing[day], state, population[candidate], cover)
            state = result[:6]
            if mask[day]:
                error = result[Q_INDEX] - obs[day]
                sse += error * error
        scores[candidate] = sse / denominator
    return scores
