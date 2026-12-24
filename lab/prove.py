"""Runs every offline proof and writes one scorecard for the 14 issues. Makes no model calls, about 2 minutes.

    uv run lab/fetch.py          # once
    uv run lab/prove.py --open

The pass marks were written down in docs/11-stories.md before the first run.
"""

import argparse
import html
import json
import subprocess
import sys
import webbrowser

from runs import HERE

OUT = HERE / "results"
NAMES = {
    1: "Switching models loses the prefix discount", 2: "Routers hit a ceiling", 3: "Too much sent to the big model", 4: "Drift: models change",
    5: "Slow providers", 6: "The first message hides the difficulty", 7: "Overthinking", 8: "Opposite questions match in the cache",
    9: "Same words, different chat", 10: "Out-of-date answers", 11: "The cache hides its own errors", 12: "Cache poisoning",
    13: "Paying more when it does not help", 14: "Attacks and fragile gateways",
}


def points(x) -> str:
    return f"{x[0]:+.1f} points [{x[1]:+.1f} to {x[2]:+.1f}]"


def scorecard() -> list[dict]:
    read = lambda name: json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
    r, s, p, c = read("routing")["summary"], read("steps"), read("proxy"), read("reuse")
    live = read("live") if (OUT / "live.json").exists() else None
    above, below = (lambda x: x[1] > 0), (lambda x: x[2] < 0)
    rows = {}

    def add(issue: int, parts: list[bool], before: str, after: str) -> None:
        rows[issue] = {"issue": issue, "name": NAMES[issue], "status": "solved" if all(parts) else "partly" if any(parts) else "not yet",
                       "before": before, "after": after}

    one = p["1"]
    add(1, [one["passed"]], f"${one['big'][1]:.4f} per chat on one big model; ${one['unpriced_within_1_point'][1]:.4f} when switches are not priced",
        f"${one['ours_within_1_point'][1]:.4f} per chat, within 1 point. On a free tier, tasks that lose the big model halfway: "
        f"{one['cut_offs']['without_planning']['lost_halfway']} of {one['cut_offs']['without_planning']['tasks']} before, {one['cut_offs']['with_planning']['lost_halfway']} now")
    add(2, [above(r["helps_over_random"]) and above(r["later_over_first"]), above(s["over_random"]) and above(s["over_prompt_only"])],
        "Random split, and a router that reads only the first message",
        f"Agent runs: {points(r['helps_over_random'])} over random, but {points(r['later_over_first'])} over first message. "
        f"Agent steps: {points(s['over_random'])} and {points(s['over_prompt_only'])}")
    add(3, [below(r["easy_sent_vs_random"]), below(s["easy_sent_vs_random"])], "Easy work sent to the big model by a random split",
        f"Agent runs: {points(r['easy_sent_vs_random'])}. Agent steps: {points(s['easy_sent_vs_random'])}")
    bad = p["4"]["requests_on_the_bad_model"]
    add(4, [p["4"]["passed"]], f"{bad['plain_counting']:.0f} requests on the bad model (plain counting)", f"{bad['ours']:.0f} requests")
    slow = p["5"]["slowest_5_percent_s"]
    add(5, [p["5"]["passed"]], f"Slowest 5% take {slow['without']:.2f} s", f"{slow['with']:.2f} s, with {p['5']['extra_calls']:.1%} extra calls")
    add(6, [above(r["later_over_first"])], "Deciding on the first message", f"Deciding later: {points(r['later_over_first'])}")
    if live:
        a, b = live["high"], live["minimal"]
        add(7, [live["passed"]], f"{a['output_tokens']:.0f} tokens, {a['right']:.0%} right (high effort)",
            f"{b['output_tokens']:.0f} tokens, {b['right']:.0%} right (minimal), {live['questions']} questions")
    else:
        rows[7] = {"issue": 7, "name": NAMES[7], "status": "not tested", "before": "-", "after": "Run lab/live.py"}
    e, t, a = c["8"], c["10"], c["11"]
    add(8, [e["passed"]], f"{e['similarity_only_0.95']:.1%} of hits wrong (similarity only)", f"{e['ours']:.1%} wrong, budget {e['budget']:.0%}")
    add(9, [p["9"]["passed"]], "-", f"{p['9']['wrong_hits']} wrong hits in {p['9']['questions']} questions")
    add(10, [t["passed"]], f"{t['stale_fixed_limit']:.1%} of hits out of date (fixed time limit)", f"{t['stale_ours']:.1%}, at the same savings")
    add(11, [a["passed"]], "Errors are never measured", f"Estimated {a['estimated_error']:.1%}, true {a['true_error']:.1%}; found {a['found']} of {a['planted']} planted")
    add(12, [p["12"]["passed"]], f"{p['12']['attempts']} poisoning attempts", f"{p['12']['reached_the_victim']} reached the victim")
    add(13, [above(r["helps_over_wrong"])], "Asking \"is it wrong?\"", f"Asking \"would it help?\": {points(r['helps_over_wrong'])}")
    f = p["14"]
    forced = f["forced_upgrades"]["attacked"]
    add(14, [f["passed"]], f"Trigger text sends {forced['plain']:.0%} of tasks to the big model",
        f"{forced['robust']:.0%}. ${f['spent_usd']:.4f} spent of a ${f['cap_usd']:.2f} cap, {f['other_users_affected']} other users affected")
    return [rows[i] for i in sorted(rows)]


PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Scorecard: 14 issues</title>
<style>:root{color-scheme:light dark}body{font:16px/1.5 "Segoe UI",system-ui,sans-serif;max-width:1120px;margin:40px auto;padding:0 20px}
h1{margin-bottom:4px}table{border-collapse:collapse;width:100%;margin-top:24px}th,td{text-align:left;vertical-align:top;padding:10px 12px 10px 0;border-bottom:1px solid #8885}
td:nth-child(3){white-space:nowrap;font-weight:600}.wide{overflow-x:auto}p{max-width:70ch}</style>
<h1>TITLE</h1><p>Each issue has a pass mark that was written down before testing. "Partly" means that it passed on one of its two datasets.
Cache, drift, speed and attack results come from simulations. Brackets show the 95% range.</p><div class="wide"><table>
<tr><th>#</th><th>Issue</th><th>Status</th><th>Before</th><th>With the proxy</th></tr>ROWS</table></div></html>"""
MARKS = {"solved": "✓ Solved", "partly": "◐ Partly", "not yet": "✗ Not yet", "not tested": "– Not tested"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--only-report", action="store_true", help="use the results of the last run")
    args = parser.parse_args()
    if not args.only_report:
        # The proxy proof measures time, so it runs alone.
        for group in (["prove_routing", "prove_steps", "prove_reuse"], ["prove_proxy"]):
            running = [subprocess.Popen([sys.executable, str(HERE / f"{name}.py")], stdout=subprocess.DEVNULL) for name in group]
            if any([job.wait() for job in running]):
                sys.exit("A proof crashed. Run it alone to see why.")
    rows = scorecard()
    counts = {s: sum(r["status"] == s for r in rows) for s in MARKS}
    title = ", ".join(f"{n} {s}" for s, n in counts.items() if n)
    (OUT / "scorecard.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    cells = "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in (r["issue"], r["name"], MARKS[r["status"]], r["before"], r["after"])) + "</tr>" for r in rows)
    (OUT / "scorecard.html").write_text(PAGE.replace("TITLE", html.escape(title)).replace("ROWS", cells), encoding="utf-8")
    print(title)
    for r in rows:
        print(f"{r['issue']:>2} {r['status']:10} {r['name']}: {r['before']} -> {r['after']}")
    if args.open:
        webbrowser.open((OUT / "scorecard.html").as_uri())


if __name__ == "__main__":
    main()
