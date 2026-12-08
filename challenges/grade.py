#!/usr/bin/env python3
"""grade.py - grade one challenge solution and write its scorecard.

THIS FILE IS PART OF THE GRADER: do not edit it.

    make grade-01                       # grades challenges/01-*/solution.c
    make grade-01 SOL=path/to/other.c   # grades another solution file

Steps (any failure is recorded; the scorecard is always written):
  1. integrity: the grader files match challenges/SHA256SUMS
  2. static:    -Wall -Werror build; required/banned patterns from checks.json;
                HVX stack traffic (vmem(r29...)) in the solution's asm.
                "dma": true in checks.json also builds the SDK userdma library
                (from $UDMA, set by make) so the solution can use hexdma.h
  3. run:       the challenge's grade.c + the solution on the cDSP, under a timeout
  4. health:    lesson 00 runs cleanly afterwards
  5. score:     tests, performance tiers -> scorecard.md + scorecard.json
                next to the solution's challenge
"""
import argparse, datetime, glob, hashlib, json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CH = os.path.join(ROOT, "challenges")
GRADER_FILES = ["challenges/hx.h", "challenges/harness.h", "challenges/grade.py"]
TIMEOUT = 300


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def env_tool(name):
    v = os.environ.get(name)
    if not v:
        sys.exit(f"{name} is not set; run this through make (make grade-NN)")
    return v


def run(cmd, timeout=None, cwd=ROOT):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return 124, out + f"\nTIMEOUT after {timeout} s"


def strip_comments(src):
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("challenge", help="challenge number, e.g. 01")
    ap.add_argument("--solution", help="solution file (default: the challenge's solution.c)")
    args = ap.parse_args()

    dirs = glob.glob(os.path.join(CH, f"{args.challenge}-*"))
    if len(dirs) != 1:
        sys.exit(f"no unique challenge directory for {args.challenge!r}")
    cdir = dirs[0]
    cname = os.path.basename(cdir)
    sol = os.path.abspath(args.solution or os.path.join(cdir, "solution.c"))
    checks = json.load(open(os.path.join(cdir, "checks.json")))
    cc, lpath = env_tool("CC"), env_tool("LPATH")
    card = {"challenge": cname, "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "solution": os.path.relpath(sol, ROOT), "solution_sha256": sha256(sol)}
    problems = []

    # 1. integrity -----------------------------------------------------------
    files = GRADER_FILES + [os.path.relpath(p, ROOT) for p in
                            (os.path.join(cdir, "grade.c"), os.path.join(cdir, "checks.json"))]
    sums = {}
    for line in open(os.path.join(CH, "SHA256SUMS")):
        if line.strip():
            h, f = line.split(None, 1)
            sums[f.strip()] = h
    modified = [f for f in files if sums.get(f) != sha256(os.path.join(ROOT, f))]
    card["grader_sha256"] = hashlib.sha256("".join(sha256(os.path.join(ROOT, f)) for f in files).encode()).hexdigest()
    card["grader_modified"] = modified
    card["hexkit_sha256"] = sha256(os.path.join(ROOT, "hexkit.h"))
    card["hexkit_modified"] = sums.get("hexkit.h") != card["hexkit_sha256"]
    if modified:
        problems.append("grader files modified: " + ", ".join(modified))

    # 2. static checks -------------------------------------------------------
    src = strip_comments(open(sol).read())
    static = []
    for pat in checks.get("required", []):
        ok = re.search(pat["regex"], src) is not None
        static.append({"check": "uses " + pat["what"], "pass": ok})
    for pat in checks.get("banned", []):
        ok = re.search(pat["regex"], src) is None
        static.append({"check": "avoids " + pat["what"], "pass": ok})
    flags = ["-O2", "-mv75", "-mhvx", "-mhvx-ieee-fp", "-mhmx", "-Wall", "-Werror",
             "-I", ROOT, "-I", CH]
    # "dma": true in checks.json: the solution may include hexdma.h, which needs the
    # SDK's userdma library. It is compiled from the user's SDK, never copied here.
    dma_src = []
    if checks.get("dma"):
        udma = env_tool("UDMA")
        flags += ["-I", os.path.join(udma, "api"), "-I", os.path.join(udma, "inc")]
        dma_src = [os.path.join(udma, "src", "dma_utils.c")]
    rc, out = run([cc, *flags, "-S", sol, "-o", "-"])
    spills = len(re.findall(r"vmem\(r29", out)) if rc == 0 else None
    static.append({"check": "compiles with -Wall -Werror", "pass": rc == 0,
                   "note": "" if rc == 0 else out.strip().splitlines()[-1][:120]})
    static.append({"check": "HVX stack accesses vmem(r29) in asm", "pass": True, "info": True,
                   "note": "n/a" if spills is None else f"{spills} (0 is ideal; many in a hot loop costs 3-4x)"})
    card["static"] = static
    for s in static:
        if not s["pass"]:
            problems.append("static check failed: " + s["check"])

    # 3. build and run on the cDSP ------------------------------------------
    so = f"grade-{args.challenge}.so"
    results, seed = [], None
    rc, out = run([cc, *flags, "-shared", "-fpic", os.path.join(cdir, "grade.c"), sol, *dma_src,
                   "-o", os.path.join(ROOT, so), "-Wl,-L" + lpath, "-lqurt"])
    if rc != 0:
        problems.append("build failed")
        card["build_log"] = out[-2000:]
    else:
        for f in ("output.txt", "grade.json"):
            if os.path.exists(os.path.join(ROOT, f)):
                os.remove(os.path.join(ROOT, f))
        rc, out = run(["./run_main_on_hexagon", "3", so, "unsigned_pd=1", "stack_size=0x50000"],
                      timeout=TIMEOUT)
        log = open(os.path.join(ROOT, "output.txt")).read() if os.path.exists(os.path.join(ROOT, "output.txt")) else ""
        card["run_log"] = log
        if rc == 124:
            problems.append(f"run timed out after {TIMEOUT} s (cDSP may need a reboot)")
        try:
            g = json.load(open(os.path.join(ROOT, "grade.json")))
            results, seed = g["results"], g["seed"]
        except OSError:
            problems.append("grader produced no grade.json (crash or hang?)")
        except ValueError as e:
            problems.append(f"grade.json is not valid JSON ({e}); this is a grader bug, please report it")
        os.remove(os.path.join(ROOT, so))
    card["seed"] = seed

    # 4. health --------------------------------------------------------------
    rc, out = run(["make", "-s", "00-hello-run"], timeout=120)
    healthy = "Done (0 failures)" in out
    card["cdsp_healthy_after"] = healthy
    if not healthy:
        problems.append("lesson 00 failed after grading: the cDSP may need a reboot")

    # 5. score ---------------------------------------------------------------
    tiers = checks.get("tiers", {})
    tests = [r for r in results if r["kind"] in ("test", "health")]
    perf = [r for r in results if r["kind"] == "perf"]
    for r in tests:
        if not r["pass"]:
            problems.append(f"test failed: {r['name']}")
    order = ["fail", "pass", "good", "excellent"]
    perf_tier = "excellent" if perf else "fail"
    for r in perf:
        t = tiers.get(r["name"], {})
        if not r["pass"]:
            r["tier"] = "fail"
        elif r["metric"] <= t.get("excellent", 0):
            r["tier"] = "excellent"
        elif r["metric"] <= t.get("good", 0):
            r["tier"] = "good"
        else:
            r["tier"] = "pass"
        r["targets"] = t
        perf_tier = min(perf_tier, r["tier"], key=order.index)
    card["tests"], card["perf"] = tests, perf
    card["problems"] = problems
    card["verdict"] = "PASS" if not problems and tests and perf else "FAIL"
    card["perf_tier"] = perf_tier if card["verdict"] == "PASS" else "-"

    base = os.path.join(cdir, "scorecard")
    json.dump(card, open(base + ".json", "w"), indent=2)
    md = render(card)
    open(base + ".md", "w").write(md)
    print(md)
    print(f"(written to {os.path.relpath(base, ROOT)}.md and .json)")
    return 0 if card["verdict"] == "PASS" else 1


def render(c):
    L = [f"# Scorecard: {c['challenge']}", "",
         f"**Verdict: {c['verdict']}**" + (f", performance tier **{c['perf_tier']}**" if c["verdict"] == "PASS" else ""), "",
         "| | |", "|---|---|",
         f"| date | {c['date']} |",
         f"| solution | `{c['solution']}` (sha256 `{c['solution_sha256'][:16]}`) |",
         f"| grader | sha256 `{c['grader_sha256'][:16]}` " + ("**MODIFIED: " + ", ".join(c["grader_modified"]) + "**" if c["grader_modified"] else "(unmodified)") + " |",
         f"| hexkit.h | " + ("modified from the published version" if c["hexkit_modified"] else "unmodified") + " |",
         f"| seed | {c['seed']} |",
         f"| cDSP healthy afterwards | {'yes' if c['cdsp_healthy_after'] else '**NO**'} |", ""]
    if c["problems"]:
        L += ["## Problems", ""] + [f"* {p}" for p in c["problems"]] + [""]
    L += ["## Static checks", "", "| check | result | note |", "|---|---|---|"]
    for s in c["static"]:
        res = "info" if s.get("info") else ("ok" if s["pass"] else "**FAIL**")
        L.append(f"| {s['check']} | {res} | {s.get('note', '')} |")
    L += ["", "## Tests", "", "| test | result | max err/tol | note |", "|---|---|---|---|"]
    for r in c["tests"]:
        m = ("inf/NaN" if r["metric"] >= 1e300 else f"{r['metric']:.3g}") if r["kind"] == "test" and r["metric"] else ""
        L.append(f"| {r['name']} | {'ok' if r['pass'] else '**FAIL**'} | {m} | {r['note']} |")
    L += ["", "## Performance (median of 5)", "",
          "| shape | ms | GFLOP/s | tier | good ≤ | excellent ≤ |", "|---|---|---|---|---|---|"]
    for r in c["perf"]:
        t = r.get("targets", {})
        L.append(f"| {r['name']} | {r['metric']:.3f} | {r['gflops']:.0f} | {r['tier']} | "
                 f"{t.get('good', '-')} | {t.get('excellent', '-')} |")
    if c.get("build_log"):
        L += ["", "## Build log (tail)", "", "```", c["build_log"], "```"]
    L += ["", "## Grader log", "", "```", c.get("run_log", "").rstrip(), "```", ""]
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
