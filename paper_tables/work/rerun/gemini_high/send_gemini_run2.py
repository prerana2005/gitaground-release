"""Second run of Gemini 3.1 Pro (thinking high) on all 59 lectures, the same paste files as the first run, sent unchanged,
to measure run-to-run variability. Answers -> review/llm_frontier/answers_api_gemini-3.1-pro-preview_high_run2/."""
import os, sys
REPO = "/Users/maitreyi/Documents/Capstone/RAG-pipeline/RAG-pipeline-llama"
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
import llm_frontier_api as o
import llm_frontier_gemini_api as g
D = o.DIR
files = o.paste_files() + o.tuning_files()
files += [(v, f"{D}/new4/{n}_{v}_PASTE_THIS.txt") for n, v in enumerate(
    ["en_chinmaya_day06", "en_chinmaya_day07", "en_chinmaya_day08", "en_chinmaya_day09"], 43)]
files += [(v, f"{D}/new4_e2/{n}_{v}_PASTE_THIS.txt") for n, v in enumerate(["video_11", "video_12", "video_13", "video_14"], 47)]
assert len(files) == 59 and len({v for v, _ in files}) == 59 and all(os.path.exists(p) for _, p in files)
# optional argument N: send only the next N lectures without an answer (so a partial run stops cleanly)
OUT = os.path.join(D, "answers_api_gemini-3.1-pro-preview_high_run2")
if len(sys.argv) > 1:
    files = [(v, p) for v, p in files if not os.path.exists(os.path.join(OUT, f"{v}.txt"))][:int(sys.argv[1])]
g.paste_files = lambda split=None: files
g.send("gemini-3.1-pro-preview", "high", "all", workers=4, tag="run2")
