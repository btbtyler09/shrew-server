#!/usr/bin/env bash
# vuln_gate.sh IMAGE [OUTDIR]  --  vulnerability gate for a shrew-server image. Run it on every image before use.
#
#   FAIL (exit 1) on:  any CRITICAL or HIGH finding, whether or not a fix exists yet; and any MEDIUM/LOW finding
#                      that has a fix and is older than its SLA (CRITICAL 30 d, HIGH 60 d, MEDIUM 90 d, LOW 180 d,
#                      counted from the advisory's publish date).
#   ERROR (exit 2) if the scan could not run or the Trivy vulnerability DB is older than 72 h (a stale DB passes
#                      images that should fail).
#   PASS  (exit 0) otherwise.
# There are no waivers, dispositions or VEX files: a statement that a finding "does not apply" is not remediation.
# Fix by bumping or removing the package, or by rebuilding on a base image that has the fix.
# Scans OS packages and Python libraries of the image (the image holds the resolved dependency versions).
# Output: OUTDIR/trivy.json (full report), OUTDIR/gate.txt (this summary). Needs docker and python3; Trivy runs from a
# pinned image (override with TRIVY=...); its DB is cached in the docker volume trivy-cache and refreshed at scan time.
set -euo pipefail
IMG=${1:?usage: vuln_gate.sh IMAGE [OUTDIR]}
OUT=${2:-vuln-gate-out/$(printf %s "$IMG" | tr '/:' '__')}
TRIVY=${TRIVY:-aquasec/trivy:0.69.1}
mkdir -p "$OUT"
# Without the two settings Trivy connects to check.trivy.dev: a version check, and data about its use.
TV=(docker run --rm -e TRIVY_DISABLE_TELEMETRY=true -e TRIVY_SKIP_VERSION_CHECK=true -v /var/run/docker.sock:/var/run/docker.sock -v trivy-cache:/root/.cache/trivy "$TRIVY")
if ! "${TV[@]}" image -q --scanners vuln --pkg-types os,library --format json "$IMG" > "$OUT/trivy.json" 2> "$OUT/trivy.err"; then
  echo "ERROR: trivy scan failed (see $OUT/trivy.err)"; exit 2
fi
"${TV[@]}" version --format json > "$OUT/trivy-version.json" 2> /dev/null || true
ID=$(docker image inspect --format '{{.Id}}' "$IMG" 2> /dev/null || echo unknown)
python3 - "$OUT/trivy.json" "$OUT/trivy-version.json" "$IMG" "$ID" <<'PY' | tee "$OUT/gate.txt"
import datetime as dt, json, sys
from collections import Counter, defaultdict
rep, ver, img, iid = sys.argv[1:5]
r = json.load(open(rep))
SLA = {"CRITICAL": 30, "HIGH": 60, "MEDIUM": 90, "LOW": 180}
now = dt.datetime.now(dt.timezone.utc)
try:
    upd = json.load(open(ver))["VulnerabilityDB"]["UpdatedAt"]
    age_h = (now - dt.datetime.fromisoformat(upd.replace("Z", "+00:00"))).total_seconds() / 3600
except Exception:
    upd, age_h = "unknown", None
print(f"image {img} ({iid[:19]})  scanned {now:%Y-%m-%d %H:%MZ}  trivy DB updated {upd}")
if age_h is None or age_h > 72:
    print("ERROR: vulnerability DB age unknown or > 72 h; refusing to pass/fail on stale data"); sys.exit(2)
cls = Counter(); cves = defaultdict(set); fix = defaultdict(set); nofix = defaultdict(set)
rows = defaultdict(lambda: defaultdict(set)); late = []
for res in r.get("Results", []):
    for v in res.get("Vulnerabilities") or []:
        sev, c = v.get("Severity", "UNKNOWN"), res.get("Class", "?")
        cls[(c, sev)] += 1; cves[sev].add(v["VulnerabilityID"])
        if sev in ("CRITICAL", "HIGH"):
            (fix if v.get("FixedVersion") else nofix)[sev].add(v["VulnerabilityID"])
            rows[(c, v["PkgName"], v["InstalledVersion"])][v.get("FixedVersion") or "no fix yet"].add((sev, v["VulnerabilityID"]))
        pub = (v.get("PublishedDate") or "")[:10]
        if sev in ("MEDIUM", "LOW") and v.get("FixedVersion") and pub and (now.date() - dt.date.fromisoformat(pub)).days > SLA[sev]:
            late.append((sev, v["VulnerabilityID"], v["PkgName"], v["InstalledVersion"], v["FixedVersion"], pub))
print("findings by class/severity:", {f"{c}/{s}": n for (c, s), n in sorted(cls.items())} or "none")
nb = sum(len(cves[s]) for s in ("CRITICAL", "HIGH"))
print(f"CRITICAL/HIGH unique CVEs: {len(cves['CRITICAL'])} critical, {len(cves['HIGH'])} high  "
      f"(fix available: {len(fix['CRITICAL'] | fix['HIGH'])}, no fix yet: {len(nofix['CRITICAL'] | nofix['HIGH']) }; OS vs Python: "
      f"{sum(n for (c, s), n in cls.items() if c == 'os-pkgs' and s in ('CRITICAL', 'HIGH'))} vs "
      f"{sum(n for (c, s), n in cls.items() if c == 'lang-pkgs' and s in ('CRITICAL', 'HIGH'))} findings)")
for (c, pkg, inst), fx in sorted(rows.items()):
    for f, items in sorted(fx.items()):
        print(f"  BLOCK {c:9s} {pkg} {inst} -> {f}: " + ", ".join(sorted(f"{s[0]}:{i}" for s, i in items)))
for l in sorted(late):
    print("  PAST-SLA", *l)
bad = nb + len(late)
print(f"GATE {'PASS' if not bad else 'FAIL'}: {nb} CRITICAL/HIGH CVEs, {len(late)} fixable MEDIUM/LOW past SLA")
sys.exit(1 if bad else 0)
PY
