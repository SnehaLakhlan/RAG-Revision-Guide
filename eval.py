from core.config import DATA_DIR  # first import (sets GPU + model folder)
import json
import time
from core.guides import load_guides
from core.revise import revise

GUIDE = "dl-prof-khapra"  # guide id of the DL playlist
WAIT = 20  # seconds between questions (Groq free tier limit). Paid plan -> 2

cases = json.loads((DATA_DIR / "eval.json").read_text(encoding="utf-8"))
titles = [video["title"].lower() for video in load_guides()[GUIDE]["videos"]]

found = cited = refused = 0
in_course = [case for case in cases if case["lecture_has"]]
seconds = []

for case in cases:
    start_time = time.time()
    result = revise(case["question"], GUIDE)
    seconds.append(time.time() - start_time)
    keywords = case["lecture_has"]

    if keywords is None:  # off-topic -> must refuse
        ok = "couldn't find" in result["answer"].lower()
        refused += ok
        print(f"{'✅' if ok else '❌'} refused | {case['question']}")
    else:
        if not any(word in title for word in keywords for title in titles):
            print(f"   ⚠ no lecture title contains {keywords}, check this question")
        right = [source for source in result["sources"] if any(word in source["label"].lower() for word in keywords)]
        found += bool(right)  # right lecture among the 6 retrieved
        cited += any(source["cited"] for source in right)  # and the answer cited it
        print(f"{'✅' if right else '❌'} found  {'✅' if any(s['cited'] for s in right) else '❌'} cited | {case['question']}")
    time.sleep(WAIT)

print(f"\nRetrieval hit@6 : {found}/{len(in_course)}")
print(f"Correct citation: {cited}/{len(in_course)}")
print(f"Correct refusal : {refused}/{len(cases) - len(in_course)}")
print(f"Avg answer time : {sum(seconds) / len(seconds):.2f} s")