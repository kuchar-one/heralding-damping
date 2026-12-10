"""Smoke test of the repository (a few minutes on one core; nothing in the repository folder is modified).

1. Every scan is rerun for its first few items (environment variable HD_LIMIT) into a temporary folder (HD_OUTDIR),
   and every new record is compared with the stored record of the same instance, key or name (floats within 1e-6,
   relative above one; lists of maxima are compared in the order of their positions theta, since equally high maxima
   of symmetric sources are found in an order that depends on round-off).
2. The JSON output of detection_rate_fidelity.py and the per-instance records of bench_newton.py are recomputed for
   their first items and compared with the stored files.
3. Every summary, table and figure script is run on the stored data with its output redirected to the temporary
   folder, and the JSON and LaTeX outputs are compared with the stored files.
4. The console output of the scripts whose logs are quoted in the paper (analytic_numbers.py, qst_verify.py,
   fock_multimode.py, chain_supremum.py, displacement_checks.py, detection_etac_table.py, supplement_tables.py,
   trials_bounds.py, trials_displaced.py, bounded_equality.py, pacs_bounded.py, worked_example_10dB.py,
   bench_newton_slow.py, fig_tilting.py, fig_landscape.py, fig_scaling.py, fig_bounded.py, fig_shapes.py,
   fig_heuristic.py, fig_applications.py, the four scripts of scripts/signal/, and erkilic_chain.py, turek_opa.py and
   squeezing_limited.py of scripts/applications/) is compared with the stored logs, and every figure script
   is checked to write its figures.  The logs are compared number by number (log_differences): the text between the
   numbers must agree up to whitespace, and the numbers within a relative 1e-6 after allowing for the rounding to the
   printed digits (a value on a rounding boundary may print with a last digit one apart on another machine), except
   that two numbers below 1e-6 in absolute value always agree.  Such numbers are round-off by nature (residuals,
   deviations from closed forms, differences of equal quantities) and differ between machines and linear-algebra
   libraries.  Integers (counts) must agree exactly.

Usage: python scripts/checks/smoke_test.py [--keep] [--verify]
  --keep    keep the temporary folder and print its path
  --verify  also run scripts/checks/verify.py (about 3 min) and compare its output with logs/verify.log
Exit status 0 if everything agrees.  The material in extras/ is not tested."""
import json, math, os, re, shutil, subprocess, sys, tempfile, time
from heralding_damping.data_io import read_jsonl, REPO

IGNORE = {"time", "time_s", "wall_seconds", "time_median_ms"}
REL_TOL = 1e-6      # records of scans (floating-point noise of the refinement)
ABS_TOL = 1e-8


def by_position(maxima):
    """Maxima in the order of their positions theta (rounded, so that round-off cannot change the order)."""
    return sorted(maxima, key=lambda q: [round(x, 6) for x in q["theta"]])


def compare(a, b, path="", out=None, rel=REL_TOL):
    """List of differences between two JSON values; floats within rel*max(1,|a|,|b|) + ABS_TOL are equal.  Lists of
    maxima (key "maxima", entries with "theta") are compared in the order of their positions."""
    out = [] if out is None else out
    if path.endswith("/maxima") and isinstance(a, list) and isinstance(b, list) and \
            all(isinstance(q, dict) and "theta" in q for q in a + b):
        a, b = by_position(a), by_position(b)
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORE:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: present in only one record")
            else:
                compare(a[k], b[k], f"{path}/{k}", out, rel)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f"{path}[{i}]", out, rel)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b:
            out.append(f"{path}: {a!r} vs {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return out
        if abs(a - b) > rel * max(1.0, abs(a), abs(b)) + ABS_TOL:
            out.append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out


NUMBER = re.compile(r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)")
LOG_REL = 1e-6      # printed numbers: relative tolerance
LOG_FLOOR = 1e-6    # two printed numbers below this in absolute value are round-off by nature and always agree


def last_digit(token):
    """Value of one unit in the last printed digit of a number with a decimal point or an exponent (0 for an
    integer such as a count of steps, which must agree exactly)."""
    mantissa, _, exponent = token.lower().partition("e")
    if "." not in mantissa and not exponent:
        return 0.0
    decimals = len(mantissa.partition(".")[2])
    return 10.0 ** (int(exponent or 0) - decimals)


def numbers_agree(x, y):
    """Two printed numbers agree if the values they were rounded from can agree within LOG_REL relative: a value
    near a rounding boundary prints as 3.75e-04 on one machine and 3.76e-04 on another.  Both below LOG_FLOOR in
    absolute value always agree."""
    u, v = float(x), float(y)
    if max(abs(u), abs(v)) < LOG_FLOOR:
        return True
    slack = 0.5 * (last_digit(x) + last_digit(y)) * (1 + 1e-9)
    return max(0.0, abs(u - v) - slack) <= LOG_REL * max(abs(u), abs(v))


def log_differences(new, stored):
    """Differences between console output and a stored log, as a list of messages (empty if they agree).

    Both texts are split into numbers (in any notation) and the text between them.  The text must agree up to
    whitespace (NumPy pads printed arrays to the width of their widest entry); the numbers must agree as in
    numbers_agree: within LOG_REL relative after allowing for the rounding to the printed digits, so a difference of
    one in the last printed digit passes and a larger one fails, or both below LOG_FLOOR in absolute value.  Integers
    (counts) must agree exactly."""
    a, b = NUMBER.split(new), NUMBER.split(stored)
    if len(a) != len(b):
        first = next((f"line {i + 1}: {x!r} against {y!r}" for i, (x, y) in enumerate(zip(new.splitlines(), stored.splitlines()))
                      if NUMBER.sub("#", x) != NUMBER.sub("#", y)),
                     f"{len(new.splitlines())} lines against {len(stored.splitlines())}")
        return [f"{len(a) // 2} numbers against {len(b) // 2} in the stored log; {first}"]
    out, line = [], 1
    for i, (x, y) in enumerate(zip(a, b)):
        if i % 2 == 0:
            if re.sub(r"\s+", "", x) != re.sub(r"\s+", "", y):
                out.append(f"line {line}: text {x.strip()[:60]!r} against {y.strip()[:60]!r}")
            line += x.count("\n")
        else:
            if not numbers_agree(x, y):
                out.append(f"line {line}: {x} against {y}")
    return out


def run(script, args, tmp, limit=None):
    env = dict(os.environ, HD_OUTDIR=tmp, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    if limit is not None:
        env["HD_LIMIT"] = str(limit)
    else:
        env.pop("HD_LIMIT", None)
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(REPO, script)] + [str(a) for a in args], cwd=REPO, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{script} {' '.join(map(str, args))} failed:\n{r.stderr[-2000:]}")
    run.stdout = r.stdout
    return time.time() - t0


def check_scan(script, args, name, ident, tmp, limit):
    """Rerun the first `limit` items of a scan and compare with the stored records of the same identifier."""
    dt = run(script, args, tmp, limit)
    new = read_jsonl(os.path.join(tmp, name), fresh=True)
    old = {ident(r): r for r in read_jsonl(os.path.join(REPO, name))}
    diffs = []
    for r in new:
        k = ident(r)
        if k not in old:
            diffs.append(f"{k}: not in the stored data")
        else:
            diffs += [f"{k}{d}" for d in compare(r, old[k])]
    return len(new), diffs, dt


def main():
    keep, with_verify = "--keep" in sys.argv, "--verify" in sys.argv
    tmp = tempfile.mkdtemp(prefix="heralding_smoke_")
    failures = 0
    key = lambda r: r["key"]
    scans = [
        ("scripts/bounded/bounded_ensembles.py", ["complex", 2, 1], "data/bounded_complex_m2.jsonl", lambda r: r["inst"], None),
        ("scripts/bounded/bounded_ensembles.py", ["real", 3, 1], "data/bounded_real_m3.jsonl", lambda r: r["inst"], None),
        ("scripts/bounded/bounded_qst.py", [], "data/bounded_qst.jsonl", lambda r: r["name"], 1),
        ("scripts/detection/detection_random.py", ["loss", 1, 11], "data/detection_random_loss_m2_s11.jsonl", key, 2),
        ("scripts/detection/detection_random.py", ["dark", 1, 12], "data/detection_random_dark_m2_s12.jsonl", key, 2),
        ("scripts/detection/detection_symmetric.py", [0, 2], "data/detection_symmetric_p0of2.jsonl", key, 2),
        ("scripts/detection/detection_qst.py", ["loss"], "data/detection_qst_loss.jsonl", key, 2),
        ("scripts/detection/detection_qst.py", ["dark"], "data/detection_qst_dark.jsonl", key, 2),
        ("scripts/detection/detection_targeted.py", [], "data/detection_targeted.jsonl", key, 2),
        ("scripts/detection/detection_m3.py", ["qst"], "data/detection_m3_qst.jsonl", key, 1),
        ("scripts/detection/detection_m3.py", ["random", 1, 13], "data/detection_m3_random.jsonl", key, 1),
        ("scripts/detection/detection_heuristic.py", [1, 31], "data/detection_heuristic_m2_s31.jsonl", lambda r: r["inst"], None),
        ("scripts/detection/detection_etac.py", [], "data/detection_etac.jsonl", key, 1),
        ("scripts/detection/detection_fidelity_qst.py", [], "data/detection_fidelity_qst.jsonl", lambda r: (r["cfg"], r["dB"], r["eta"]), 1),
        ("scripts/detection/detection_etac_gain.py", [0.8], "data/detection_etac_gain_eta0.8.jsonl", key, 2),
        ("scripts/detection/detection_search_checks.py", ["ideal"], "data/detection_search_checks_ideal.jsonl", key, 2),
        ("scripts/detection/detection_search_checks.py", ["fine"], "data/detection_search_checks_fine.jsonl", key, 1),
        ("scripts/detection/detection_squeezing_at_maxima.py", [], "data/detection_squeezing_at_maxima.jsonl", key, 2),
    ]
    for script, args, name, ident, limit in scans:
        try:
            n, diffs, dt = check_scan(script, args, name, ident, tmp, limit)
        except Exception as e:
            failures += 1
            print(f"FAIL  {script} {' '.join(map(str, args))}: {e}")
            continue
        status = "ok  " if (n > 0 and not diffs) else "FAIL"
        failures += status == "FAIL"
        print(f"{status}  {script} {' '.join(map(str, args))}: {n} record(s) rerun and compared ({dt:.0f} s)" + ("" if n else ", no records written"))
        for d in diffs[:5]:
            print("        ", d)
    # partial reruns of the small JSON computations
    partial = [
        ("scripts/detection/detection_rate_fidelity.py", 1, "data/detection_rate_fidelity.json",
         lambda d: dict(curve=d["trade_off"][0]["curve"], front0=d["trade_off"][0]["front"][0], example0=d["examples"][0])),
    ]
    # 'polish' counts the extra full Newton steps after the stopping test lambda^2/2 < 1e-12 that still lower the
    # residual of the mean-matching condition; at residuals near 1e-13 this depends on round-off, and Table S1 does not
    # use it.  The Newton step counts are compared.
    partial.append(("scripts/ideal/bench_newton.py", None, "data/bench_newton_first.json",
                    lambda d: [{k: v for k, v in r.items() if k != "polish"} for r in d["first"]]))
    partial_args = {"scripts/ideal/bench_newton.py": ["first"]}
    for script, lim, name, part in partial:
        try:
            dt = run(script, partial_args.get(script, []), tmp, lim)
            diffs = compare(part(json.load(open(os.path.join(tmp, name)))), part(json.load(open(os.path.join(REPO, name)))))
        except Exception as e:
            failures += 1
            print(f"FAIL  {script}: {e}")
            continue
        status = "ok  " if not diffs else "FAIL"
        failures += status == "FAIL"
        print(f"{status}  {script}: first item(s) of {name} recomputed and compared ({dt:.0f} s)")
        for d in diffs[:5]:
            print("        ", d)
    summaries = [
        ("scripts/bounded/bounded_summary.py", ["data/bounded_summary.json"]),
        ("scripts/detection/detection_summary.py", ["data/detection_summary.json"]),
        ("scripts/detection/detection_etac_summary.py", ["data/detection_etac_summary.json"]),
        ("scripts/detection/detection_etac_table.py", ["tables/detection_etac_table.tex", "data/detection_etac_table.json"]),
        ("scripts/tables/supplement_tables.py", ["tables/supplement_tables.tex"]),
        ("scripts/scaling/trials_summary.py", ["data/trials_summary.json"]),
    ]
    for f in ("data/detection_fidelity_qst.jsonl", "data/detection_etac_gain_eta0.8.jsonl"):   # summaries must read the stored data, not partial reruns
        if os.path.exists(os.path.join(tmp, f)):
            os.remove(os.path.join(tmp, f))
    for script, outputs in summaries:
        try:
            dt = run(script, [], tmp)
            diffs = []
            for f in outputs:
                if f.endswith(".json"):
                    diffs += [f"{f}{d}" for d in compare(json.load(open(os.path.join(tmp, f))), json.load(open(os.path.join(REPO, f))), rel=1e-12)]
                elif open(os.path.join(tmp, f)).read() != open(os.path.join(REPO, f)).read():
                    diffs.append(f"{f}: differs from the stored file")
        except Exception as e:
            failures += 1
            print(f"FAIL  {script}: {e}")
            continue
        status = "ok  " if not diffs else "FAIL"
        failures += status == "FAIL"
        print(f"{status}  {script}: {', '.join(outputs)} {'identical to the stored files' if not diffs else ''} ({dt:.0f} s)")
        for d in diffs[:5]:
            print("        ", d)
    for script, log in (("scripts/scaling/analytic_numbers.py", "logs/analytic_numbers.log"), ("scripts/checks/qst_verify.py", "logs/qst_verify.log"), ("scripts/checks/displacement_checks.py", "logs/displacement_checks.log"),
                        ("scripts/detection/detection_etac_table.py", "logs/detection_etac_table.log"), ("scripts/detection/detection_profiles.py", "logs/detection_profiles.log"), ("scripts/tables/supplement_tables.py", "logs/supplement_tables.log"), ("scripts/scaling/trials_bounds.py", "logs/trials_bounds.log"),
                        ("scripts/scaling/trials_displaced.py", "logs/trials_displaced.log"), ("scripts/scaling/fock_multimode.py", "logs/fock_multimode.log"),
                        ("scripts/ideal/chain_supremum.py", "logs/chain_supremum.log"), ("scripts/bounded/bounded_equality.py", "logs/bounded_equality.log"), ("scripts/scaling/pacs_bounded.py", "logs/pacs_bounded.log"),
                        ("scripts/figures/fig_tilting.py", "logs/fig_tilting.log"), ("scripts/figures/fig_landscape.py", "logs/fig_landscape.log"), ("scripts/figures/fig_scaling.py", "logs/fig_scaling.log"), ("scripts/figures/fig_bounded.py", "logs/fig_bounded.log"),
                        ("scripts/figures/fig_shapes.py", "logs/fig_shapes.log"), ("scripts/figures/fig_heuristic.py", "logs/fig_heuristic.log"),
                        ("scripts/figures/fig_applications.py", "logs/fig_applications.log"),
                        ("scripts/bounded/worked_example_10dB.py", "logs/worked_example_10dB.log"), ("scripts/ideal/bench_newton_slow.py", "logs/bench_newton_slow.log"),
                        ("scripts/signal/multimode_signal.py", "logs/multimode_signal.log"), ("scripts/signal/multisignal_checks.py", "logs/multisignal_checks.log"),
                        ("scripts/signal/multisignal_scaling.py", "logs/multisignal_scaling.log"), ("scripts/signal/multisignal_t5b.py", "logs/multisignal_t5b.log"),
                        ("scripts/applications/erkilic_chain.py", "logs/erkilic_chain.log"), ("scripts/applications/turek_opa.py", "logs/turek_opa.log"),
                        ("scripts/applications/squeezing_limited.py", "logs/squeezing_limited.log")):
        try:
            dt = run(script, [], tmp)
            diffs = log_differences(run.stdout, open(os.path.join(REPO, log)).read())
        except Exception as e:
            diffs, dt = [str(e)], 0
        failures += bool(diffs)
        print(f"{'FAIL' if diffs else 'ok  '}  {script}: console output {'differs from' if diffs else 'agrees with'} {log} ({dt:.0f} s)")
        for d in diffs[:5]:
            print("        ", d)
    for script, fig in (("scripts/figures/fig_tilting.py", "figures/tilting.pdf"), ("scripts/figures/fig_landscape.py", "figures/landscape.pdf"), ("scripts/figures/fig_scaling.py", "figures/scaling.pdf"), ("scripts/figures/fig_bounded.py", "figures/bounded.pdf"), ("scripts/figures/fig_bounded.py", "figures/bounded_random.pdf"),
                        ("scripts/figures/fig_detection.py", "figures/detection.pdf"), ("scripts/figures/fig_detection.py", "figures/detection_etac.pdf"), ("scripts/figures/fig_shapes.py", "figures/shapes.pdf"),
                        ("scripts/figures/fig_detection.py", "figures/rate_fidelity.pdf"), ("scripts/figures/fig_heuristic.py", "figures/heuristic.pdf"),
                        ("scripts/figures/fig_applications.py", "figures/applications_fock_idler.pdf"), ("scripts/figures/fig_applications.py", "figures/applications_chain_bound.pdf")):
        try:
            dt = run(script, [], tmp)
            ok = os.path.getsize(os.path.join(tmp, fig)) > 1000
        except Exception as e:
            ok, dt = False, 0
            print("        ", e)
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'}  {script}: {fig} written ({dt:.0f} s)")
    if with_verify:
        try:
            dt = run("scripts/checks/verify.py", [], tmp)
            diffs = log_differences(run.stdout, open(os.path.join(REPO, "logs/verify.log")).read())
        except Exception as e:
            diffs, dt = [str(e)], 0
        failures += bool(diffs)
        print(f"{'FAIL' if diffs else 'ok  '}  scripts/checks/verify.py: console output {'differs from' if diffs else 'agrees with'} logs/verify.log ({dt:.0f} s)")
        for d in diffs[:5]:
            print("        ", d)
    print("all checks passed" if failures == 0 else f"{failures} check(s) failed")
    if keep:
        print("temporary folder:", tmp)
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
