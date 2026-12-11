"""Core logic of the Smart Irrigation project.
Functions between the markers are copied verbatim from smart_irrigation_project_1.ipynb
(data pipeline stages 1-4 and the six optimisation algorithms), so the dashboard shows
exactly what the notebook computes."""
import csv, io, json, math, random, re, statistics, time
from datetime import date, timedelta
from pathlib import Path

FARM_LATITUDE, FARM_ELEVATION_M = 30.33, 20.0
def set_site(meta):
    global FARM_LATITUDE, FARM_ELEVATION_M
    FARM_LATITUDE, FARM_ELEVATION_M = meta["latitude"], meta["elevation_m"]

# ---- notebook cell 9 (Stage 2: FAO-56 ETo) ----
def extraterrestrial_radiation(day):
    """Top-of-atmosphere radiation in MJ/m2/day (FAO-56 eq. 21)."""
    j = day.timetuple().tm_yday
    lat = math.radians(FARM_LATITUDE)
    distance = 1.0 + 0.033 * math.cos(2 * math.pi * j / 365)
    declination = 0.409 * math.sin(2 * math.pi * j / 365 - 1.39)
    cos_ws = max(-1.0, min(1.0, -math.tan(lat) * math.tan(declination)))
    ws = math.acos(cos_ws)
    ra = (24 * 60 / math.pi) * 0.0820 * distance
    return ra * (ws * math.sin(lat) * math.sin(declination)
                 + math.cos(lat) * math.cos(declination) * math.sin(ws))

def svp(t):
    """Saturation vapour pressure in kPa (FAO-56 eq. 11)."""
    return 0.6108 * math.exp(17.27 * t / (t + 237.3))

def compute_eto(row):
    """FAO-56 Penman-Monteith reference ET in mm/day (eq. 6)."""
    t_mean, t_max, t_min = row["t_mean"], row["t_max"], row["t_min"]
    pressure = 101.3 * ((293 - 0.0065 * FARM_ELEVATION_M) / 293) ** 5.26
    gamma = 0.000665 * pressure
    e_sat = (svp(t_max) + svp(t_min)) / 2
    e_act = e_sat * row["humidity"] / 100
    deficit = e_sat - e_act
    delta = 4098 * svp(t_mean) / (t_mean + 237.3) ** 2
    clear_sky = (0.75 + 2e-5 * FARM_ELEVATION_M) * extraterrestrial_radiation(row["date"])
    ratio = min(1.0, row["solar"] / clear_sky) if clear_sky > 0 else 1.0
    net_sw = 0.77 * row["solar"]
    net_lw = (4.903e-9 * ((t_max + 273.16) ** 4 + (t_min + 273.16) ** 4) / 2
              * (0.34 - 0.14 * math.sqrt(max(e_act, 0))) * (1.35 * ratio - 0.35))
    net_rad = net_sw - net_lw
    eto = ((0.408 * delta * net_rad
            + gamma * 900 / (t_mean + 273) * row["wind"] * deficit)
           / (delta + gamma * (1 + 0.34 * row["wind"])))
    return max(0.0, eto)

# ---- notebook cell 12 (Stage 3) ----
# Crop and soil settings. Root depth and p are typical FAO-56 values.
ZONES = [
    {"name": "Z1", "crop": "Wheat",  "area": 6000.0, "kc": 1.15, "root_m": 1.00, "p": 0.55, "sensitivity": 0.72, "stage": 0.90},
    {"name": "Z2", "crop": "Tomato", "area": 4500.0, "kc": 1.15, "root_m": 0.70, "p": 0.40, "sensitivity": 0.88, "stage": 1.00},
    {"name": "Z3", "crop": "Onion",  "area": 8000.0, "kc": 1.05, "root_m": 0.40, "p": 0.30, "sensitivity": 0.68, "stage": 0.70},
    {"name": "Z4", "crop": "Potato", "area": 5500.0, "kc": 1.15, "root_m": 0.50, "p": 0.35, "sensitivity": 0.80, "stage": 0.85},
    {"name": "Z5", "crop": "Maize",  "area": 7000.0, "kc": 1.20, "root_m": 1.00, "p": 0.55, "sensitivity": 0.82, "stage": 0.95},
]
THETA_FC = 0.30
THETA_WP = 0.15
EFFICIENCY = 0.85

def weekly_balance(block, zone):
    """Daily soil-water balance over one week. Returns net need (mm), soil moisture and water totals."""
    taw = 1000 * (THETA_FC - THETA_WP) * zone["root_m"]
    depletion = 0.0
    depletion_sum = 0.0
    for r in block:
        depletion += zone["kc"] * r["eto"]
        rain_used = min(r["rain"], depletion)
        depletion -= rain_used
        depletion_sum += min(depletion, taw)
    mean_depletion = depletion_sum / len(block)
    theta = THETA_FC - mean_depletion / (1000 * zone["root_m"])
    theta = max(THETA_WP, min(THETA_FC, theta))
    return depletion, theta

# ---- notebook cell 15 (Stage 4) ----
# Fuzzy sets (triangles): (left, peak, right)
MOISTURE_LOW = (0.00, 0.12, 0.24)
MOISTURE_MEDIUM = (0.18, 0.27, 0.36)
MOISTURE_HIGH = (0.31, 0.44, 0.70)
TEMPERATURE_LOW = (5.0, 14.0, 23.0)
TEMPERATURE_MEDIUM = (19.0, 28.0, 35.0)
TEMPERATURE_HIGH = (31.0, 39.0, 55.0)

def membership(value, triangle):
    """How strongly a value belongs to a triangle, from 0 to 1."""
    left, peak, right = triangle
    if value <= left or value >= right:
        return 0.0
    if value <= peak:
        return (value - left) / (peak - left)
    return (right - value) / (right - peak)

def fuzzy_priority(theta, temperature, rain_mm, sensitivity, stage):
    """Priority score from 0 (can wait) to 100 (urgent), using six rules."""
    dry = membership(theta, MOISTURE_LOW)
    medium = membership(theta, MOISTURE_MEDIUM)
    wet = membership(theta, MOISTURE_HIGH)
    cool = membership(temperature, TEMPERATURE_LOW)
    warm = membership(temperature, TEMPERATURE_MEDIUM)
    hot = membership(temperature, TEMPERATURE_HIGH)

    rules = [
        (min(dry, hot), 95.0),
        (min(dry, warm), 78.0),
        (min(medium, hot), 74.0),
        (0.75 * min(dry, cool), 68.0),
        (min(medium, warm), 50.0),
        (min(wet, max(cool, warm)), 22.0),
    ]
    strength = sum(s for s, _ in rules)
    base = sum(s * o for s, o in rules) / strength if strength > 0 else 50.0

    rain_stress = max(0.0, 1.0 - min(rain_mm, 20.0) / 20.0)
    modifier = (0.75 + 0.35 * sensitivity) * (0.80 + 0.30 * stage) * (0.72 + 0.28 * rain_stress)
    return max(1.0, min(100.0, base * modifier))

# ---- notebook cells 17-23 (algorithms) ----

# shared helpers
def repair(x, demands, budget):
    fixed = []
    for i in range(len(demands)):
        fixed.append(min(max(x[i], 0.0), demands[i]))
    total = sum(fixed)
    if total > budget and total > 0.0:
        scale = budget / total
        fixed = [v * scale for v in fixed]
    return fixed

def random_solution(demands, budget, rng):
    return repair([rng.uniform(0.0, d) for d in demands], demands, budget)

def objective(x, demands, weights):
    total = 0.0
    for i in range(len(demands)):
        if demands[i] <= 0.0:
            continue
        s = max(0.0, 1.0 - x[i] / demands[i])
        total += weights[i] * s * s
    return total

def priority_first(demands, weights, budget):
    order = sorted(range(len(demands)), key=lambda i: weights[i], reverse=True)
    x = [0.0] * len(demands)
    left = budget
    for i in order:
        give = min(demands[i], left)
        x[i] = give
        left -= give
        if left <= 0.0:
            break
    return x

def diversity(pop, demands):
    """Average pairwise distance between solutions, scaled by total demand (0 = all identical)."""
    total = sum(demands)
    n = len(pop)
    if n < 2 or total <= 0.0:
        return 0.0
    s, pairs = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            s += sum(abs(pop[i][k] - pop[j][k]) for k in range(len(demands)))
            pairs += 1
    return s / pairs / total

def replace_worst(pop, fitness, count, demands, budget, rng):
    """Diversity preservation (random immigrants): replace the `count` worst members."""
    order = sorted(range(len(pop)), key=lambda i: fitness[i], reverse=True)
    replaced = order[:count]
    for i in replaced:
        pop[i] = random_solution(demands, budget, rng)
    return replaced

def _finish(best_x, best_j, evals, history, div_hist):
    return {"best_x": best_x, "best_j": best_j, "evaluations": evals,
            "history": history, "diversity": div_hist}

#  Genetic Algorithm
GA_DEFAULT = {"pop_size": 20, "mutation_prob": 0.2, "immigrant_frac": 0.0, "div_threshold": 0.05}

def run_ga(demands, weights, budget, max_evals, seed, pop_size=20, mutation_prob=0.2,
           immigrant_frac=0.0, div_threshold=0.05):
    rng = random.Random(seed)
    n = len(demands)
    elite = 2
    pop = [random_solution(demands, budget, rng) for _ in range(pop_size)]
    fit = [objective(x, demands, weights) for x in pop]
    evals = pop_size
    bi = min(range(pop_size), key=lambda i: fit[i])
    best_x, best_j = list(pop[bi]), fit[bi]
    history, div_hist = [best_j], [diversity(pop, demands)]

    def tournament():
        cands = [rng.randrange(pop_size) for _ in range(3)]
        return pop[min(cands, key=lambda i: fit[i])]

    while evals < max_evals:
        order = sorted(range(pop_size), key=lambda i: fit[i])
        new = [list(pop[order[i]]) for i in range(elite)]
        while len(new) < pop_size:
            a, b = tournament(), tournament()
            child = []
            for k in range(n):
                blend = rng.random()
                v = blend * a[k] + (1.0 - blend) * b[k]
                if rng.random() < mutation_prob:
                    v += rng.gauss(0.0, 0.1 * demands[k])
                child.append(v)
            new.append(repair(child, demands, budget))
        pop = new
        fit = []
        for x in pop:
            if evals >= max_evals:
                break
            fit.append(objective(x, demands, weights))
            evals += 1
        pop = pop[:len(fit)]
        # diversity preservation: random immigrants when the population has collapsed
        if immigrant_frac > 0.0 and len(fit) == pop_size and diversity(pop, demands) < div_threshold:
            cnt = max(1, int(immigrant_frac * pop_size))
            cand = list(range(elite, pop_size))
            cand.sort(key=lambda i: fit[i], reverse=True)
            for i in cand[:cnt]:
                if evals >= max_evals:
                    break
                pop[i] = random_solution(demands, budget, rng)
                fit[i] = objective(pop[i], demands, weights)
                evals += 1
        for i in range(len(fit)):
            if fit[i] < best_j:
                best_j, best_x = fit[i], list(pop[i])
        history.append(best_j)
        div_hist.append(diversity(pop, demands))
    return _finish(best_x, best_j, evals, history, div_hist)
#  Particle Swarm Optimisation
def run_pso(demands, weights, budget, max_evals, seed, swarm_size=20, inertia=0.72,
            c1=1.5, c2=1.5, immigrant_frac=0.0, div_threshold=0.05):
    rng = random.Random(seed)
    n = len(demands)
    pos = [random_solution(demands, budget, rng) for _ in range(swarm_size)]
    vel = [[0.0] * n for _ in range(swarm_size)]
    pbest = [list(p) for p in pos]
    pbest_j = [objective(p, demands, weights) for p in pos]
    evals = swarm_size
    gi = min(range(swarm_size), key=lambda i: pbest_j[i])
    gbest, gbest_j = list(pbest[gi]), pbest_j[gi]
    history, div_hist = [gbest_j], [diversity(pos, demands)]
    while evals < max_evals:
        for i in range(swarm_size):
            if evals >= max_evals:
                break
            for k in range(n):
                r1, r2 = rng.random(), rng.random()
                v = (inertia * vel[i][k] + c1 * r1 * (pbest[i][k] - pos[i][k])
                     + c2 * r2 * (gbest[k] - pos[i][k]))
                lim = 0.2 * demands[k]
                v = max(-lim, min(lim, v))
                vel[i][k] = v
                pos[i][k] += v
            pos[i] = repair(pos[i], demands, budget)
            val = objective(pos[i], demands, weights)
            evals += 1
            if val < pbest_j[i]:
                pbest_j[i], pbest[i] = val, list(pos[i])
                if val < gbest_j:
                    gbest_j, gbest = val, list(pos[i])
        if immigrant_frac > 0.0 and diversity(pos, demands) < div_threshold:
            cnt = max(1, int(immigrant_frac * swarm_size))
            worst = sorted(range(swarm_size), key=lambda i: pbest_j[i], reverse=True)[:cnt]
            for i in worst:
                pos[i] = random_solution(demands, budget, rng)
                vel[i] = [0.0] * n
                pbest[i] = list(pos[i])
                pbest_j[i] = objective(pos[i], demands, weights)
                evals += 1
        history.append(gbest_j)
        div_hist.append(diversity(pos, demands))
    return _finish(gbest, gbest_j, evals, history, div_hist)
#  Differential Evolution (DE/rand/1/bin)
def run_de(demands, weights, budget, max_evals, seed, pop_size=20, F=0.7, CR=0.8,
           immigrant_frac=0.0, div_threshold=0.05):
    rng = random.Random(seed)
    n = len(demands)
    pop = [random_solution(demands, budget, rng) for _ in range(pop_size)]
    fit = [objective(x, demands, weights) for x in pop]
    evals = pop_size
    bi = min(range(pop_size), key=lambda i: fit[i])
    best_x, best_j = list(pop[bi]), fit[bi]
    history, div_hist = [best_j], [diversity(pop, demands)]
    while evals < max_evals:
        for i in range(pop_size):
            if evals >= max_evals:
                break
            a, b, c = rng.sample([j for j in range(pop_size) if j != i], 3)
            jrand = rng.randrange(n)
            trial = []
            for k in range(n):
                if rng.random() < CR or k == jrand:
                    trial.append(pop[a][k] + F * (pop[b][k] - pop[c][k]))
                else:
                    trial.append(pop[i][k])
            trial = repair(trial, demands, budget)
            val = objective(trial, demands, weights)
            evals += 1
            if val <= fit[i]:
                pop[i], fit[i] = trial, val
                if val < best_j:
                    best_j, best_x = val, list(trial)
        if immigrant_frac > 0.0 and evals < max_evals and diversity(pop, demands) < div_threshold:
            cnt = max(1, int(immigrant_frac * pop_size))
            for i in replace_worst(pop, fit, cnt, demands, budget, rng):
                if evals >= max_evals:
                    break
                fit[i] = objective(pop[i], demands, weights)
                evals += 1
                if fit[i] < best_j:
                    best_j, best_x = fit[i], list(pop[i])
        history.append(best_j)
        div_hist.append(diversity(pop, demands))
    return _finish(best_x, best_j, evals, history, div_hist)


# Grey Wolf Optimiser
def run_gwo(demands, weights, budget, max_evals, seed, pack_size=20, a_max=2.0,
            immigrant_frac=0.0, div_threshold=0.05):
    rng = random.Random(seed)
    n = len(demands)
    wolves = [random_solution(demands, budget, rng) for _ in range(pack_size)]
    fit = [objective(w, demands, weights) for w in wolves]
    evals = pack_size

    def leaders():
        o = sorted(range(pack_size), key=lambda i: fit[i])
        return [list(wolves[o[0]]), list(wolves[o[1]]), list(wolves[o[2]])]

    alpha, beta, delta = leaders()
    best_x, best_j = list(alpha), min(fit)
    history, div_hist = [best_j], [diversity(wolves, demands)]

    def move(leader_v, wolf_v, a):
        A = 2.0 * a * rng.random() - a
        C = 2.0 * rng.random()
        return leader_v - A * abs(C * leader_v - wolf_v)

    while evals < max_evals:
        a = a_max - a_max * evals / max_evals
        for i in range(pack_size):
            if evals >= max_evals:
                break
            new = []
            for k in range(n):
                s = (move(alpha[k], wolves[i][k], a) + move(beta[k], wolves[i][k], a)
                     + move(delta[k], wolves[i][k], a)) / 3.0
                new.append(s)
            wolves[i] = repair(new, demands, budget)
            fit[i] = objective(wolves[i], demands, weights)
            evals += 1
            if fit[i] < best_j:
                best_j, best_x = fit[i], list(wolves[i])
        if immigrant_frac > 0.0 and evals < max_evals and diversity(wolves, demands) < div_threshold:
            cnt = max(1, int(immigrant_frac * pack_size))
            for i in replace_worst(wolves, fit, cnt, demands, budget, rng):
                if evals >= max_evals:
                    break
                fit[i] = objective(wolves[i], demands, weights)
                evals += 1
        alpha, beta, delta = leaders()
        history.append(best_j)
        div_hist.append(diversity(wolves, demands))
    return _finish(best_x, best_j, evals, history, div_hist)
#  Simulated Annealing
def run_sa(demands, weights, budget, max_evals, seed, temp_start=0.01, temp_end=1e-5, step_frac=0.02):
    rng = random.Random(seed)
    n = len(demands)
    cur = random_solution(demands, budget, rng)
    left = budget - sum(cur)
    for i in range(n):
        extra = min(demands[i] - cur[i], left)
        if extra > 0.0:
            cur[i] += extra
            left -= extra
    cur_j = objective(cur, demands, weights)
    best_x, best_j = list(cur), cur_j
    evals = 1
    history, div_hist = [best_j], [0.0]
    while evals < max_evals:
        T = temp_start * (temp_end / temp_start) ** (evals / max_evals)
        i = rng.randrange(n)
        j = rng.randrange(n)
        if j == i:
            j = (i + 1) % n
        step = rng.gauss(0.0, step_frac * demands[i])
        low = max(-cur[i], cur[j] - demands[j])
        high = min(demands[i] - cur[i], cur[j])
        step = max(low, min(high, step))
        cand = list(cur)
        cand[i] += step
        cand[j] -= step
        val = objective(cand, demands, weights)
        evals += 1
        ch = val - cur_j
        if ch <= 0.0 or rng.random() < math.exp(-ch / T):
            cur, cur_j = cand, val
            if cur_j < best_j:
                best_j, best_x = cur_j, list(cur)
        history.append(best_j)
        div_hist.append(0.0)
    return _finish(best_x, best_j, evals, history, div_hist)

#  Ant Colony Optimisation (ACO_R)
def run_aco(demands, weights, budget, max_evals, seed, archive_size=10, locality=0.5,
            ants=10, xi=0.85):
    rng = random.Random(seed)
    n = len(demands)
    arch = [random_solution(demands, budget, rng) for _ in range(archive_size)]
    arch_j = [objective(x, demands, weights) for x in arch]
    evals = archive_size

    def sort_trim():
        o = sorted(range(len(arch)), key=lambda i: arch_j[i])
        arch[:] = [arch[i] for i in o][:archive_size]
        arch_j[:] = [arch_j[i] for i in o][:archive_size]

    sort_trim()
    best_x, best_j = list(arch[0]), arch_j[0]
    history, div_hist = [best_j], [diversity(arch, demands)]
    while evals < max_evals:
        rw = [math.exp(-(r ** 2) / (2.0 * (locality * archive_size) ** 2)) for r in range(archive_size)]
        tw = sum(rw)
        new = []
        for _ in range(ants):
            if evals >= max_evals:
                break
            pick, run, g = rng.random() * tw, 0.0, archive_size - 1
            for idx in range(archive_size):
                run += rw[idx]
                if run >= pick:
                    g = idx
                    break
            x = []
            for k in range(n):
                spread = sum(abs(o[k] - arch[g][k]) for o in arch)
                sigma = xi * spread / (archive_size - 1)
                x.append(rng.gauss(arch[g][k], sigma))
            x = repair(x, demands, budget)
            val = objective(x, demands, weights)
            evals += 1
            new.append((val, x))
            if val < best_j:
                best_j, best_x = val, list(x)
        for val, x in new:
            arch.append(x)
            arch_j.append(val)
        sort_trim()
        history.append(best_j)
        div_hist.append(diversity(arch, demands))
    return _finish(best_x, best_j, evals, history, div_hist)

def fill_budget(x, demands, weights, budget):
    fixed = list(x)
    left = budget - sum(fixed)
    for i in sorted(range(len(demands)), key=lambda i: weights[i], reverse=True):
        if left <= 0.0:
            break
        add = min(demands[i] - fixed[i], left)
        if add > 0.0:
            fixed[i] += add
            left -= add
    return fixed

def convex_benchmark(demands, weights, budget):
    if budget >= sum(demands):
        return list(demands)
    def split(lam):
        out = []
        for d, w in zip(demands, weights):
            if d <= 0.0:
                out.append(0.0)
                continue
            out.append(min(d, max(0.0, d * (1.0 - lam * d / (2.0 * w)))))
        return out
    lo, hi = 0.0, 10.0
    for _ in range(200):
        lam = (lo + hi) / 2.0
        if sum(split(lam)) > budget:
            lo = lam
        else:
            hi = lam
    return split(hi)
# ---- dashboard glue (mirrors notebook cells 6, 12, 15) ----
HEADER = "YEAR,DOY,T2M,T2M_MAX,T2M_MIN,RH2M,WS2M,ALLSKY_SFC_SW_DWN,PRECTOTCORR"
FILL_VALUE = -999.0

REQUIRED_COLUMNS = ["YEAR", "DOY", "T2M", "T2M_MAX", "T2M_MIN", "RH2M", "WS2M", "ALLSKY_SFC_SW_DWN", "PRECTOTCORR"]

class DataError(ValueError):
    """Raised when the uploaded file cannot be used. `checks` holds the validation counts, if any."""
    def __init__(self, message, checks=None):
        super().__init__(message)
        self.checks = checks or {}

def parse_power(text):
    """Read a NASA POWER daily CSV by column name (order and extra columns do not matter)."""
    lat = re.search(r"latitude\s+([\d.]+)", text)
    elev = re.search(r"=\s*([\d.]+)\s*meters", text)
    if not lat or not elev:
        raise DataError("Latitude or elevation not found in the file header. Use the NASA POWER daily CSV as downloaded.")
    meta = {"latitude": float(lat.group(1)), "elevation_m": float(elev.group(1))}
    lines = [l.strip() for l in text.splitlines()]
    start = next((i for i, l in enumerate(lines) if "YEAR" in [c.strip().upper() for c in l.split(",")]), None)
    if start is None:
        raise DataError("Data header not found (a line with a YEAR column).")
    reader = csv.DictReader(lines[start:])
    missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise DataError("Missing columns in the file: " + ", ".join(missing))
    rows = []
    for r in reader:
        if not (r.get("YEAR") or "").strip():
            continue
        try:
            day = date(int(r["YEAR"]), 1, 1) + timedelta(days=int(r["DOY"]) - 1)
            rows.append({"date": day, "t_mean": float(r["T2M"]), "t_max": float(r["T2M_MAX"]),
                         "t_min": float(r["T2M_MIN"]), "humidity": float(r["RH2M"]),
                         "wind": float(r["WS2M"]), "solar": float(r["ALLSKY_SFC_SW_DWN"]),
                         "rain": float(r["PRECTOTCORR"])})
        except (ValueError, TypeError) as e:
            raise DataError(f"Bad value on file line {reader.line_num}: {e}")
    if not rows:
        raise DataError("The file has a header but no data rows.")
    rows.sort(key=lambda r: r["date"])
    numeric = ["t_mean", "t_max", "t_min", "humidity", "wind", "solar", "rain"]
    dates = [r["date"] for r in rows]
    checks = {
        "Missing values (-999)": sum(1 for r in rows for k in numeric if r[k] == FILL_VALUE),
        "Duplicate dates": len(dates) - len(set(dates)),
        "Missing days": (dates[-1] - dates[0]).days + 1 - len(rows),
        "Tmax < Tmin": sum(1 for r in rows if r["t_max"] < r["t_min"]),
        "Humidity outside 0-100": sum(1 for r in rows if not 0 <= r["humidity"] <= 100),
        "Negative rain": sum(1 for r in rows if r["rain"] < 0),
    }
    return rows, meta, checks

def fuzzy_detail(theta, temperature, rain_mm, sensitivity, stage):
    """Same maths as fuzzy_priority, but also returns the rule strengths (for display)."""
    dry, medium, wet = (membership(theta, t) for t in (MOISTURE_LOW, MOISTURE_MEDIUM, MOISTURE_HIGH))
    cool, warm, hot = (membership(temperature, t) for t in (TEMPERATURE_LOW, TEMPERATURE_MEDIUM, TEMPERATURE_HIGH))
    rules = [("IF moisture is Low AND temperature is High", min(dry, hot), 95.0),
             ("IF moisture is Low AND temperature is Medium", min(dry, warm), 78.0),
             ("IF moisture is Medium AND temperature is High", min(medium, hot), 74.0),
             ("IF moisture is Low AND temperature is Low (x0.75)", 0.75 * min(dry, cool), 68.0),
             ("IF moisture is Medium AND temperature is Medium", min(medium, warm), 50.0),
             ("IF moisture is High AND temperature is Low/Medium", min(wet, max(cool, warm)), 22.0)]
    strength = sum(s for _, s, _ in rules)
    base = sum(s * o for _, s, o in rules) / strength if strength > 0 else 50.0
    rain_stress = max(0.0, 1.0 - min(rain_mm, 20.0) / 20.0)
    modifier = (0.75 + 0.35 * sensitivity) * (0.80 + 0.30 * stage) * (0.72 + 0.28 * rain_stress)
    return rules, base, modifier, max(1.0, min(100.0, base * modifier))

def build_model(text):
    """CSV text -> (daily rows with ETo, site meta, validation checks, weekly table).
    Same rule as the notebook (Stage 1): any failed check stops the pipeline."""
    rows, meta, checks = parse_power(text)
    if any(checks.values()):
        raise DataError("The data did not pass validation, so nothing was computed. Fix the file first.", checks)
    set_site(meta)
    for r in rows:
        r["eto"] = round(compute_eto(r), 4)  # rounded like the notebook's daily_eto.csv
    weeks = []
    for k in range(len(rows) // 7):
        block = rows[7 * k: 7 * k + 7]
        w = {"start": block[0]["date"], "end": block[-1]["date"],
             "t_max": statistics.mean(r["t_max"] for r in block),
             "rain": sum(r["rain"] for r in block), "theta": [], "need_L": []}
        for z in ZONES:
            net_mm, theta = weekly_balance(block, z)
            w["theta"].append(theta)
            w["need_L"].append(max(0.0, net_mm) * z["area"] / EFFICIENCY)
        w["scores"] = [fuzzy_priority(w["theta"][i], w["t_max"], w["rain"], z["sensitivity"], z["stage"])
                       for i, z in enumerate(ZONES)]
        tot = sum(w["scores"])
        w["weights"] = [s / tot for s in w["scores"]]
        weeks.append(w)
    return rows, meta, checks, weeks

# ---- algorithm registry (settings = notebook GRID / DEFAULT) ----
ALG = {"GA": run_ga, "PSO": run_pso, "DE": run_de, "GWO": run_gwo, "SA": run_sa, "ACO": run_aco}
FULL_NAME = {"GA": "Genetic Algorithm", "PSO": "Particle Swarm", "DE": "Differential Evolution",
             "GWO": "Grey Wolf Optimiser", "SA": "Simulated Annealing", "ACO": "Ant Colony (ACO_R)"}
GRID = {"GA": {"pop_size": [10, 20, 40], "mutation_prob": [0.1, 0.2, 0.4]},
        "PSO": {"inertia": [0.4, 0.72, 0.9], "c1": [1.0, 1.5, 2.0]},
        "DE": {"F": [0.5, 0.7, 0.9], "CR": [0.5, 0.8, 0.95]},
        "GWO": {"pack_size": [10, 20, 40], "a_max": [1.0, 2.0, 3.0]},
        "SA": {"temp_start": [0.001, 0.01, 0.1], "step_frac": [0.005, 0.02, 0.05]},
        "ACO": {"archive_size": [5, 10, 20], "locality": [0.1, 0.5, 1.0]}}
DEFAULT = {"GA": {"pop_size": 20, "mutation_prob": 0.2}, "PSO": {"inertia": 0.72, "c1": 1.5},
           "DE": {"F": 0.7, "CR": 0.8}, "GWO": {"pack_size": 20, "a_max": 2.0},
           "SA": {"temp_start": 0.01, "step_frac": 0.02}, "ACO": {"archive_size": 10, "locality": 0.5}}
HAS_DIVERSITY = {"GA", "PSO", "DE", "GWO"}

def run_one(alg, params, demands, weights, budget, evals, seed, immigrants=False):
    p = dict(params)
    if alg == "PSO":
        p["c2"] = p["c1"]
    if immigrants and alg in HAS_DIVERSITY:
        p.update(immigrant_frac=0.2, div_threshold=0.05)
    t0 = time.time()
    out = ALG[alg](demands, weights, budget, evals, seed, **p)
    elapsed = time.time() - t0
    x = fill_budget(out["best_x"], demands, weights, budget)
    J = objective(x, demands, weights)
    qp = objective(convex_benchmark(demands, weights, budget), demands, weights)
    out.update(x=x, J=J, qp=qp, gap=100.0 * (J - qp) / qp if qp > 1e-12 else 0.0, time=elapsed,
               violations=int(any(v < -1e-6 or v > d + 1e-6 for v, d in zip(x, demands)) or sum(x) > budget + 1e-6))
    return out

# ---- notebook study results (the results_300/ and results_3000/ folders written by the notebook) ----
APP_DIR = Path(__file__).resolve().parent

def load_study(folder):
    """Read one notebook results folder. Missing files come back as None, nothing is invented."""
    folder = Path(folder)
    if not folder.is_dir():
        return None

    def read(name):
        p = folder / name
        return p.read_text(encoding="utf-8") if p.exists() else None

    best, inst = read("best_settings.json"), read("instances.json")
    out = {"folder": folder.name,
           "best": json.loads(best) if best else None,
           "instances": json.loads(inst) if inst else None,
           "statistics": read("statistics.txt")}
    for key, name in [("test_summary", "test_summary.csv"), ("tuning_summary", "tuning_summary.csv"),
                      ("pairwise", "stats_pairwise.csv")]:
        t = read(name)
        out[key] = list(csv.DictReader(io.StringIO(t))) if t else None
    return out

def budget_of(study):
    """'results_300' -> 300, or None if the folder name does not end in a number."""
    tail = study["folder"].rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else None

def best_tuned_algorithm(study):
    """Same rule as the notebook's Stage 8: the tuned setting with the lowest mean test gap."""
    rows = [r for r in (study.get("test_summary") or []) if r["setting"].endswith(" tuned")]
    if not rows:
        return None
    return min(rows, key=lambda r: float(r["mean_gap_pct"]))["setting"].replace(" tuned", "")
