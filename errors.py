import os
import json

import dataset as ds
from demo_video import final_hits
from evaluation import match_pairs

# Where the final system's detections go on the test set: right instrument, a real hit but the
# wrong instrument, or a duplicate/extra detection with no unmatched real hit at that time.

if __name__ == "__main__":
    settings = json.load(open(os.path.join(ds.JSON_DIR, "results.json")))["stages"][-1]
    right = wrong = other = 0
    for name in ds.track_names("test"):
        _, final = final_hits(name, settings)
        truth = ds.load_true_hits(name)
        all_hits = [(t, "x") for t, _ in ds.load_labels(name)]
        n_right = len(match_pairs(final, truth, 0.05))
        n_real = len(match_pairs([(t, "x") for t, _ in final], all_hits, 0.05))
        right += n_right
        wrong += n_real - n_right
        other += len(final) - n_real
    total = right + wrong + other
    print(f"{total} detections: right instrument {right} ({right / total:.0%}), "
          f"real hit but wrong instrument {wrong} ({wrong / total:.0%}), "
          f"no unmatched real hit {other} ({other / total:.0%})")
