"""Read TCGA trajectory-store items (smb-trajectory-v2 format) into what this project needs.

Per patient: the pathology tiles (uint8, 3x224x224, 0.5 um/px), tile metadata, the EHR text records decoded back
to strings with the store's pinned tokenizer (Qwen3-0.6B), and the OS target at the (single) TCGA landmark.
"""

import torch
from litdata import StreamingDataset
from torch.utils.data import Dataset

from .codec import decode_tiles, load_extras
from .paths import STORE, TOKENIZER

_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer

        _TOK = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    return _TOK


def text_records(stream):
    """[{kind, day, text}] for a tokenized text stream (ehr / genomics)."""
    cu = stream["cu_seqlens"].tolist()
    ids = stream["input_ids"]
    tok = tokenizer()
    return [
        {"kind": int(stream["kind"][r]), "day": int(stream["days_offset"][r]),
         "text": tok.decode(ids[cu[r]:cu[r + 1]].tolist())}
        for r in range(len(cu) - 1)
    ]


def os_target(item):
    """(time_days, event, valid) for OS at the last landmark."""
    surv = load_extras(item["extras"])[-1]["target"]["survival"]
    j = surv["names"].index("OS")
    return float(surv["time"][j]), bool(surv["event"][j]), bool(surv["valid"][j])


class PatientTiles(Dataset):
    """Map-style view over a store split; item = dict(patient_id, tiles uint8 [n,3,224,224], tile_meta, texts, os)."""

    def __init__(self, split, indices, decode_tiles=True):
        self.split, self.indices, self.decode_tiles = split, list(indices), decode_tiles
        self.ds = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self.ds is None:  # one reader per worker process
            self.ds = StreamingDataset(str(STORE / self.split))
        item = self.ds[self.indices[i]]
        rec = item["record"]
        p = rec["pathology"]
        n = int(p["kind"].numel())
        tiles = decode_tiles(p) if (self.decode_tiles and n) else torch.zeros(0, 3, 224, 224, dtype=torch.uint8)
        time, event, valid = os_target(item)
        return {
            "patient_id": item["patient_id"],
            "split": self.split,
            "index": self.indices[i],
            "tiles": tiles,
            "asset_id": p["asset_id"].clone(),
            "row_index": p["row_index"].clone(),
            "image_info": p["image_info"].float().clone(),
            "days_offset": p["days_offset"].clone(),
            "ehr": text_records(rec["ehr"]),
            "genomics": text_records(rec["genomics"]),
            "landmark": int(item["landmarks"][-1]),
            "os_time": time, "os_event": event, "os_valid": valid,
        }


def store_len(split):
    return len(StreamingDataset(str(STORE / split)))
