"""Audit decoded EHR text for outcome leakage and summarise what the text contains (reads patients.jsonl).

Flags any record whose text mentions vital status, death, follow-up or survival time. Writes
EMB/text_audit.json (counts, top record headers, flagged examples) and prints a summary.

    python -m jepa.text_audit
"""

import collections
import glob
import json
import re

from .paths import EMB

LEAK = re.compile(r"vital|deceas|dead\b|death|died|follow[- _]?up|last[_ ]contact|survival|days_to_(death|last)|"
                  r"\bOS\b|overall[_ ]survival|alive|living|censor", re.I)


def main():
    pats = []
    for f in sorted(glob.glob(str(EMB / "wsi" / "*" / "rank*" / "part*.patients.jsonl"))):
        pats.extend(json.loads(line) for line in open(f))
    heads, kinds, flagged, n_rec, n_with = collections.Counter(), collections.Counter(), [], 0, 0
    lens = []
    for p in pats:
        n_with += bool(p["ehr"])
        for r in p["ehr"]:
            n_rec += 1
            kinds[r["kind"]] += 1
            lens.append(len(r["text"]))
            for key in re.findall(r"([A-Z][A-Z_ ]{2,40})=", r["text"]):
                heads[key.strip()] += 1
            m = LEAK.search(r["text"])
            if m:
                i = m.start()
                flagged.append({"patient_id": p["patient_id"], "match": m.group(0),
                                "context": r["text"][max(0, i - 120): i + 160]})
    match_counts = collections.Counter(f["match"].lower() for f in flagged)
    out = {"patients": len(pats), "patients_with_text": n_with, "records": n_rec,
           "record_kinds": dict(kinds), "chars_per_record_median": sorted(lens)[len(lens) // 2] if lens else 0,
           "top_fields": heads.most_common(60), "flagged_records": len(flagged),
           "flagged_patients": len({f["patient_id"] for f in flagged}), "flag_terms": match_counts.most_common(),
           "flag_examples": flagged[:60]}
    json.dump(out, open(EMB / "text_audit.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "flag_examples"}, indent=1))
    for f in flagged[:15]:
        print("--", f["patient_id"], f["match"], "|", f["context"].replace("\n", " "))


if __name__ == "__main__":
    main()
