"""Frame-to-frame jitter of the beam measurement, from the running app.

    python3 tools/beam_jitter.py            # 60 s, http://127.0.0.1:5000, device vision
    python3 tools/beam_jitter.py 30 --url http://127.0.0.1:5000 --device vision

Keep the beam still (robot idle) while it runs. Polls the device's live data
(read only), one sample per analysed frame, and prints the standard deviation
and peak-to-peak of the reported centre and diameter, and of the per-frame
values (raw_x_um & co.) when the analysis averages frames (smooth_frames).
"""

import argparse
import json
import statistics
import time
import urllib.request


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("seconds", nargs="?", type=float, default=60.0)
    ap.add_argument("--url", default="http://127.0.0.1:5000")
    ap.add_argument("--device", default="vision")
    a = ap.parse_args(argv)
    url = f"{a.url}/api/devices/{a.device}/live"
    rows, t0 = {}, time.time()
    while time.time() - t0 < a.seconds:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                d = json.load(r).get("telemetry") or {}
        except OSError:
            time.sleep(0.2)
            continue
        if d.get("found") and d.get("frame") not in rows:
            rows[d["frame"]] = d
        time.sleep(0.03)
    rows = list(rows.values())
    if len(rows) < 5:
        raise SystemExit(f"only {len(rows)} frames with a beam: is the analysis running?")
    print(f"{len(rows)} frames with a beam in {a.seconds:.0f} s")

    def show(label, values):
        print(f"  {label:22s} sd {statistics.pstdev(values):6.2f} um   "
              f"peak-to-peak {max(values) - min(values):6.2f} um")
    for key in ("x_um", "y_um", "diameter_um"):
        show(f"reported {key}", [r[key] for r in rows])
    if all(r.get("raw_x_um") is not None for r in rows):
        for key in ("x_um", "y_um", "diameter_um"):
            show(f"per-frame {key}", [r["raw_" + key] for r in rows])


if __name__ == "__main__":
    main()
