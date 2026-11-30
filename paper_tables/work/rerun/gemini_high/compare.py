"""Gemini high run 1 vs run 2 (same prompt, model, effort): agreement between runs, and Strict F1 of Gemini alone and GitaGround-3L."""
import csv, sys
R = "/Users/maitreyi/Documents/Capstone/RAG-pipeline/RAG-pipeline-llama"
sys.path.insert(0, R); sys.path.insert(0, R + "/scripts")
from evalkit import load_gold, score
import gemini_runs_55
D = "/Users/maitreyi/Documents/Capstone/review/gemini_run2"
lectures, gold, _ = load_gold()
S = lambda s: [x for x in s.split(";") if x]
rd = lambda f: {r["unit_id"]: r for r in csv.DictReader(open(f"{D}/{f}"))}
a, b = rd("all59_gemini_run1.csv"), rd("all59_gemini_run2.csv")
# run 2 with the English veto kept as in run 1 (the veto set depends on the cue only)
for u, r in b.items():
    r["veto_kept"] = "" if a[u]["improved_layer"].startswith("1") else r["improved_3l"]
G = dict(gemini_runs_55.groups() + [("New E2 English (video_11-14)", ["video_11", "video_12", "video_13", "video_14"])])
tune = G["Tuning Kannada"] + G["Tuning English"] if "Tuning Kannada" in G else None
groups = [(g, vs) for g, vs in G.items()]
test = [v for g, vs in groups if not g.startswith("Tuning") and not g.startswith("All") for v in vs]
en = lambda vs: [v for v in vs if any(v in G[g] for g in G if "English" in g or "Chinmaya" in g)]
kn = lambda vs: [v for v in vs if v not in en(vs)]
rows = [("All 50 test", test), ("  Kannada test", kn(test)), ("  English test", en(test))] + [(g, vs) for g, vs in groups]
out = [f"{'group':34}{'lect':>5}{'pass':>6}  {'same label':>10}  {'Gem r1':>7}{'Gem r2':>7}{'diff':>7}   {'3L r1':>6}{'3L r2':>7}{'diff':>7}{'3L r2 veto':>11}   dig.w/verse r1 r2"]
for name, vs in rows:
    us = [u for v in vs for u in lectures[v]]
    same = sum(set(S(a[u]["gemini"])) == set(S(b[u]["gemini"])) for u in us)
    f = lambda d, k: score(gold, {u: S(d[u][k]) for u in us}, lectures, vs)["F1"]
    s1, s2, t1, t2, t3 = f(a, "gemini"), f(b, "gemini"), f(a, "improved_3l"), f(b, "improved_3l"), f(b, "veto_kept")
    dg = [u for u in us if not gold[u]]
    out.append(f"{name[:34]:34}{len(vs):>5}{len(us):>6}  {same / len(us):>10.1%}  {s1:7.3f}{s2:7.3f}{s2 - s1:+7.3f}   {t1:6.3f}{t2:7.3f}{t2 - t1:+7.3f}{t3:11.3f}   "
               f"{sum(bool(S(a[u]['gemini'])) for u in dg):>5}{sum(bool(S(b[u]['gemini'])) for u in dg):>4} of {len(dg)}")
out.append("\nper test lecture: Gemini F1 run1 / run2, passages with a different label")
for v in test:
    f = lambda d: score(gold, {u: S(d[u]["gemini"]) for u in lectures[v]}, lectures, [v])["F1"]
    out.append(f"  {v:26}{f(a):7.3f}{f(b):7.3f}{f(b) - f(a):+7.3f}  {sum(set(S(a[u]['gemini'])) != set(S(b[u]['gemini'])) for u in lectures[v]):>4} of {len(lectures[v])}")
print("\n".join(out)); open(f"{D}/compare.txt", "w").write("\n".join(out) + "\n")
