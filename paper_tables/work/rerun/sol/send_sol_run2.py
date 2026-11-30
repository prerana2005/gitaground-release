"""Second run of GPT-6.1 Sol (effort high) on all 59 lectures, the same paste files as the first run, sent unchanged,
to measure run-to-run variability. Answers -> review/sol_run2/answers_gpt-6.1-sol/ (first run untouched)."""
import os, sys
REPO = "/Users/maitreyi/Documents/Capstone/RAG-pipeline/RAG-pipeline-llama"
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import llm_frontier_api as o
D = o.DIR
files = o.paste_files() + o.tuning_files()
files += [(v, f"{D}/new4/{n}_{v}_PASTE_THIS.txt") for n, v in enumerate(
    ["en_chinmaya_day06", "en_chinmaya_day07", "en_chinmaya_day08", "en_chinmaya_day09"], 43)]
files += [(v, f"{D}/new4_e2/{n}_{v}_PASTE_THIS.txt") for n, v in enumerate(["video_11", "video_12", "video_13", "video_14"], 47)]
assert len(files) == 59 and len({v for v, _ in files}) == 59 and all(os.path.exists(p) for _, p in files)
o.DIR = "/Users/maitreyi/Documents/Capstone/review/sol_run2"
o.paste_files = lambda split=None: files
o.send("gpt-6.1-sol", "high", "all")
