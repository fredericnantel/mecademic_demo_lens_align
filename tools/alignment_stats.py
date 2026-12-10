"""How often alignment needed more than one move per target, from the vision logs.

    python tools/alignment_stats.py                       # all of logs/devices/vision.log*
    python tools/alignment_stats.py --since "2026-11-27 09:00"
    python tools/alignment_stats.py path/to/vision.log ...

Reads the lines beam_alignment logs ("camera/processing delay" starts a new
lens, "move N: ..." and "target N done: K move(s)"). Prints the share of
targets needing 2+ moves, overall, for the first 5 targets of each lens
(calibration only) and later ones (calibration + what alignment learned), and
what the second move corrected:

  A  first move had a z move, second corrected x/y   (z coupling: calibration)
  B  first move x/y only, second corrected z         (size was near its tolerance)
  C  both moves x/y only                              (x/y map)
  D  both moves had a z move                          (focus curve)
"""

import argparse
import glob
import re
import sys
from collections import Counter

MOVE = re.compile(r"move (\d+): \(([-+.\d]+), ([-+.\d]+), ([-+.\d]+)\) mm")
DONE = re.compile(r"target \d+ done: (\d+) move")
KINDS = {"A": "z move, then x/y fix", "B": "x/y move, then z fix",
         "C": "x/y move, then x/y fix", "D": "z move, then z fix"}


def read(paths, since):
    lines = []
    for path in paths:
        with open(path, errors="ignore") as fh:
            lines += [l for l in fh if "beam_alignment" in l and l[:19] >= since]
    lines.sort(key=lambda l: l[:19])
    targets, moves, lens, index = [], [], 0, 0      # (lens, index in lens, n moves, [dz...])
    for line in lines:
        if "camera/processing delay" in line:
            lens, index, moves = lens + 1, 0, []
        m = MOVE.search(line)
        if m:
            moves.append((float(m[2]), float(m[3]), float(m[4])))
            continue
        m = DONE.search(line)
        if m:
            targets.append((lens, index, int(m[1]), moves))
            index, moves = index + 1, []
    return targets


def kind(moves):
    z1, z2 = moves[0][2] != 0.0, moves[1][2] != 0.0
    return {(True, False): "A", (False, True): "B", (False, False): "C", (True, True): "D"}[(z1, z2)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="*", help="vision log files (default logs/devices/vision.log*)")
    ap.add_argument("--since", default="", help='only lines from this time on, "YYYY-MM-DD HH:MM"')
    args = ap.parse_args(argv)
    paths = args.logs or sorted(glob.glob("logs/devices/vision.log*"))
    if not paths:
        sys.exit("no log files (run from the repo root, or pass them)")
    targets = read(paths, args.since)
    if not targets:
        sys.exit("no alignment found in " + ", ".join(paths))

    def share(sel):
        n = len(sel)
        k = sum(t[2] > 1 for t in sel)
        return f"{k:4d} of {n:5d} targets  ({100 * k / n:4.1f} %)" if n else "   -"
    print(f"lenses: {len({t[0] for t in targets})}")
    print(f"2+ moves, all       : {share(targets)}")
    print(f"2+ moves, first 5   : {share([t for t in targets if t[1] < 5])}")
    print(f"2+ moves, later     : {share([t for t in targets if t[1] >= 5])}")
    kinds = Counter(kind(t[3]) for t in targets if t[2] > 1 and len(t[3]) > 1)
    for k, n in sorted(kinds.items()):
        print(f"  {k} {KINDS[k]:24s}: {n}")


if __name__ == "__main__":
    main()
