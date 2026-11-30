"""allsys.py gemini (high), with the Gemini labels parsed from an answer folder for all 59 lectures.
run1 = the first run (answers_api_gemini-3.1-pro-preview_high; must reproduce gemini_high_59.csv and all59_gemini.csv),
run2 = the second run (..._high_run2). Outputs -> review/gemini_run2/. partial = run 2 where answered, run 1 elsewhere. Usage: gemini_cascade.py run1|run2|partial"""
import csv, os, re, sys
R = "/Users/maitreyi/Documents/Capstone/RAG-pipeline/RAG-pipeline-llama"
SPIN = "/Users/maitreyi/Documents/Capstone/review/paper_v7_work/new4e2"
OUTD = "/Users/maitreyi/Documents/Capstone/review/gemini_run2"
sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "scripts"))
from evalkit import load_csv, load_gold
from llm_frontier import DIR, parse
import gemini_runs_55, new4_gemini3l, step4_viterbi
import improved3l_55 as m
run = sys.argv[1]
NEWE2 = ["video_11", "video_12", "video_13", "video_14"]
step4_viterbi.FEATS = m.FEATS = os.path.join(SPIN, "step2_features_full.npz")
new4_gemini3l.SILVER = os.path.join(SPIN, "silver")
_g = gemini_runs_55.groups
m.groups = lambda: _g() + [("New E2 English (video_11-14)", NEWE2)]
lectures, _, _ = load_gold()
TUNE = set(m.TUNE["kn"] + m.TUNE["en"])
def idfile(v):
    for d in ("tuning", "", "new4", "new4_e2"):
        p = os.path.join(DIR, d, f"{v}_ids.csv")
        if os.path.exists(p) and (d == "tuning") == (v in TUNE):
            return p
    raise FileNotFoundError(v)
ans = os.path.join(DIR, "answers_api_gemini-3.1-pro-preview_high" + ("" if run == "run1" else "_run2"))
problems, lab = [], {}
for v in lectures:
    f = os.path.join(ans, "tuning" if (run == "run1" and v in TUNE) else "", f"{v}.txt")
    if run == "partial" and not os.path.exists(f):          # partial run 2: lectures not yet re-run keep run 1
        f = os.path.join(DIR, "answers_api_gemini-3.1-pro-preview_high", "tuning" if v in TUNE else "", f"{v}.txt")
    p, pr = parse(f, [(r["passage_id"], r["unit_id"]) for r in load_csv(idfile(v))])
    problems.append(f"{v}: missing {len(pr['missing'])} unparsed {len(pr['unparsed'])} outside Ch2 {pr['outside_ch2']}")
    lab.update({u: p.get(u, []) for u in lectures[v]})
assert len(lectures) == 59
gcsv = os.path.join(OUTD, f"gemini_high_59_{run}.csv")
order = [r["unit_id"] for r in csv.DictReader(open(os.path.join(SPIN, "gemini_high_59.csv"), encoding="utf-8"))]
vid = {u: v for v in lectures for u in lectures[v]}
with open(gcsv, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["unit_id", "video_file", "refs"])
    for u in order:
        w.writerow([u, vid[u], ";".join(lab[u])])
src = open(m.__file__, encoding="utf-8").read()
for fname in ("cue_all", "main"):
    fn = re.search(rf"\ndef {fname}\(.*?(?=\n\n\ndef |\n\n\nif __name__)", src, re.S).group(0)
    reps = [("for v in NEW4 for u in lectures[v]", "for v in NEW4 + NEWE2 for u in lectures[v]")] if fname == "cue_all" else [
        ('G = [(g, vs) for g, vs in groups() if not (which == "sol" and vs == NEW4)]', "G = groups()"),
        ('    assert len(allv) == (55 if which == "gemini" else 51), len(allv)\n', ""),
        ('("All 42 test", test),', '("All 42 test", test), ("42 test + new E2 4 (46)", test + NEWE2), '
         '("All test: 42 + Chinmaya 4 + new E2 4 (50)", test + NEW4 + NEWE2), '
         '("All E2 English test", G[3][1] + NEWE2), ("All E3 English", G[5][1] + NEW4),'),
        ('stem = "improved3l_55" if which == "gemini" else "improved3l_sol51"', 'stem = "all59_gemini_" + OUTTAG'),
        ('os.path.join(HERE, "results", f"{stem}', 'os.path.join(SP, f"{stem}')]
    for a, b in reps:
        assert a in fn, (fname, a)
        fn = fn.replace(a, b)
    g = vars(m); g.update(NEWE2=NEWE2, SP=OUTD, OUTTAG=run)
    exec(fn, g)
m.main("gemini", gcsv)
bad = [p for p in problems if not p.endswith("missing 0 unparsed 0 outside Ch2 0")]
print("\nanswer check:\n  " + ("\n  ".join(bad) if bad else "all clean"))
