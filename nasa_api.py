"""NASA JPL Horizons API client for fetching real-time celestial body state vectors."""

import datetime
import json
import re
import urllib.request
import os

# Bodies to fetch on startup: NASA Horizons ID + physical constants
BODIES_TO_FETCH = [
    {"name": "Sun", "id": "10", "mass": 1.989e30, "radius": 16, "phys_r": 696340000},
    {"name": "Mercury", "id": "199", "mass": 3.285e23, "radius": 4, "phys_r": 2439700},
    {"name": "Venus", "id": "299", "mass": 4.867e24, "radius": 6, "phys_r": 6051800},
    {"name": "Earth", "id": "399", "mass": 5.972e24, "radius": 7, "phys_r": 6371000},
    {"name": "Moon", "id": "301", "mass": 7.342e22, "radius": 2, "phys_r": 1737400},
    {"name": "Mars", "id": "499", "mass": 6.390e23, "radius": 5, "phys_r": 3389500},
    {"name": "Jupiter", "id": "599", "mass": 1.898e27, "radius": 12, "phys_r": 69911000},
    {"name": "Saturn", "id": "699", "mass": 5.683e26, "radius": 10, "phys_r": 58232000},
]

# V3 Upgrade:  local caching to avoid hitting Horizons every run
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nasa_cache.json")
CACHE_TTL_SECONDS = 24 * 60 * 60    # 24 hours, or once per day caching

def _load_cache():
    """Reads on-disk cache, returns {} if missing"""
    if not os.path.exists(CACHE_FILE):
        return {}
    try:
        with open(CACHE_FILE, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}

def _save_cache(cache):
    try:
        with open(CACHE_FILE, "w") as f:
            json.dump(cache, f, indent=2)
    except OSError as e:
        print(f"Warning: could not write NASA cache file ({e}). Continuing without persisting cache.")


def get_nasa_telemetry(body_id, use_cache=True):
    """Fetches real time state vectors from NASA."""

    cache = _load_cache() if use_cache else {}
    cached_entry = cache.get(body_id)

    if cached_entry:
        age_seconds = datetime.datetime.now(datetime.UTC).timestamp() - cached_entry["fetched_at"]
        if age_seconds < CACHE_TTL_SECONDS:
            print(f" -> Using cached telemetry for body {body_id} ({age_seconds / 3600:.1f}h old).")
            return tuple(cached_entry["vectors"])

    # Getting current timestamp
    now = datetime.datetime.now(datetime.UTC)
    start_str = now.strftime("%Y-%m-%d %H:%M")
    end_str = (now + datetime.timedelta(minutes=10)).strftime("%Y-%m-%d %H:%M")

    # API request url structure
    base_url = "https://ssd.jpl.nasa.gov/api/horizons.api"
    params = (
        f"format=json&COMMAND='{body_id}'&OBJ_DATA='NO'&CENTER='500@0'&"
        f"MAKE_EPHEM='YES'&EPHEM_TYPE='VECTORS'&START_TIME='{start_str}'&"
        f"STOP_TIME='{end_str}'&STEP_SIZE='1m'&OUT_UNITS='KM-S'&VEC_LABELS='YES'"
    )
    full_url = base_url + "?" + params.replace(" ", "%20").replace("'", "%27").replace(":", "%3A")

    try:
        # pull data
        request = urllib.request.Request(
            full_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        response = urllib.request.urlopen(request, timeout=10)
        data = json.loads(response.read().decode("utf-8"))

        if "error" in data:
            raise ValueError(f"Horizons API error: {data['error']}")

        result_text = data.get("result", "")

        # Pull position ("X = ... Y = ... Z = ...") and velocity ("VX= ... VY= ... VZ= ...")
        # lines by content, since their offset from $$SOE isn't fixed (there's a date
        # line in between) and Horizons' spacing around negative numbers is inconsistent.
        num = r"[-+]?\d+\.\d+E[+-]\d+"
        pos_match = re.search(
            rf"X\s*=\s*({num})\s*Y\s*=\s*({num})\s*Z\s*=\s*({num})", result_text
        )
        vel_match = re.search(
            rf"VX\s*=\s*({num})\s*VY\s*=\s*({num})\s*VZ\s*=\s*({num})", result_text
        )

        if not pos_match or not vel_match:
            raise ValueError("Could not locate position/velocity vectors in response.")

        x = float(pos_match.group(1)) * 1000.0  # km -> m
        y = float(pos_match.group(2)) * 1000.0
        vx = float(vel_match.group(1)) * 1000.0  # km/s -> m/s
        vy = float(vel_match.group(2)) * 1000.0

        if use_cache:
            cache[body_id] = {
                "vectors": [x, y, vx, vy],
                "fetched_at": datetime.datetime.now(datetime.UTC).timestamp(),
            }
            _save_cache(cache)

        print(f" -> NASA data fetch success: Body ID {body_id} mapped accurately.")
        return x, y, vx, vy

    except Exception as e:
        print(f"NASA line error for ID {body_id}: {e}. Engaging fallback models.")
        return None