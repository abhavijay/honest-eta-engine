"""Synthetic multi-platform delivery orders (swap with a real CSV using the same columns)."""
import numpy as np, pandas as pd

# prep mean (min), base handling, speed km/h, mean distance km, rain sensitivity
PLATFORMS = {"Food": (18, 4, 22, 4.5, 1.0), "Quick-Commerce": (4, 3, 20, 1.8, 1.3),
             "Grocery": (15, 6, 20, 4.0, 1.0), "Pharmacy": (7, 3, 24, 3.0, 0.8),
             "Parcel": (9, 5, 23, 7.0, 1.1)}
CITIES = {"Bengaluru": 1.20, "Mumbai": 1.15, "Delhi NCR": 1.10, "Hyderabad": 1.00}

def generate(n=25000, seed=42):
    r = np.random.default_rng(seed)
    names = np.array(list(PLATFORMS))
    p = r.choice(names, n, p=[.35, .30, .15, .08, .12])
    prep_m, handle, speed, dist_m, sens = np.array([PLATFORMS[x] for x in p]).T
    city = r.choice(list(CITIES), n)
    day = np.sort(r.integers(0, 180, n))
    hour = r.integers(7, 24, n)
    rain = r.choice([0, 1, 2], n, p=[.75, .18, .07])          # none, light, heavy
    traffic = np.clip(r.normal(4, 1.8, n) + 2.5*np.isin(hour, [8, 9, 10, 18, 19, 20]), 0, 10)
    festival = (r.random(180) < .06)[day].astype(int)
    batch = r.choice([1, 2, 3], n, p=[.65, .27, .08])
    items = 1 + r.poisson(np.where(p == "Grocery", 9, 2))
    dist = np.clip(r.gamma(3, dist_m/3), .3, 18)
    prep = prep_m + .5*items + 3*festival + 3*np.isin(hour, [12, 13, 19, 20, 21])
    ride = dist/speed*60 * np.array([CITIES[c] for c in city]) * (1 + .09*traffic)
    delay = sens*(2.5*rain + .35*rain*traffic) + 4*(batch-1) + 2*festival
    noise_scale = 1 + 1.6*rain*sens + .2*traffic + 1.5*(batch-1) + 2*festival
    noise = (r.gamma(2, 1, n) - 2) * noise_scale              # right-skewed: long late tail
    minutes = np.clip(handle + prep + ride + delay + noise, 5, None)
    return pd.DataFrame(dict(day=day, platform=p, city=city, hour=hour, rain=rain,
        traffic=traffic.round(1), festival=festival, batch=batch, items=items,
        distance_km=dist.round(2), delivery_min=minutes.round(1)))

if __name__ == "__main__":
    generate().to_csv("orders.csv", index=False)
    print("orders.csv written")
