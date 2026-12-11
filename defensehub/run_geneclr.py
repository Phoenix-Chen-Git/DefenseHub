"""Stage 2b: offline GPU GeneCLR-DF inference on the unified ORF table.

Uses the GeneCLR-DF code bundled in the `defense-finder` package, local weights, contig-aware
64/32 sliding windows (windows never cross contig boundaries).
"""
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def run_geneclr(workdir, cfg, token_budget=16384, context_batch=32):
    import numpy as np
    import pandas as pd
    import torch
    import defense_finder
    from defense_finder.GeneCLR_DF import geneclr_helper as gch
    from defense_finder.GeneCLR_DF.geneclr.datamodule_inference import InferenceGeneFragmentCollate

    pkg = Path(defense_finder.__file__).parent
    model_dir = Path(cfg["geneclr_models"])
    ckpt = model_dir / "classifier" / "geneCLR_weights_inference.ckpt"
    esm = model_dir / "esm2"
    config_yaml = pkg / "GeneCLR_DF" / "finetuning_config_minimal.yaml"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for GeneCLR-DF")

    orfs = pd.read_csv(Path(workdir) / "prep" / "orfs.tsv", sep="\t")
    # GeneCLR convention: for minus-strand genes start>end
    starts = np.where(orfs.strand == "-", orfs.end, orfs.start).astype(np.float32)
    ends = np.where(orfs.strand == "-", orfs.start, orfs.end).astype(np.float32)
    sequences = orfs.sequence.tolist()

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    collate = InferenceGeneFragmentCollate(esm_model_path=str(esm), tokenizer_path=str(esm),
                                           device=device, seq_len=64)
    collate._load_esm()
    model = gch.load_geneclr_classification_for_inference(str(ckpt), str(config_yaml), device=device)

    # --- embeddings (unique truncated sequences once) ---
    uniq = list(dict.fromkeys(s[:1022] for s in sequences))
    uidx = {s: i for i, s in enumerate(uniq)}
    emb = torch.empty((len(uniq), 480), dtype=torch.float32)
    order = sorted(range(len(uniq)), key=lambda i: len(uniq[i]))
    pos = 0
    while pos < len(order):
        count = 1
        while (pos + count < len(order) and count < 128
               and (len(uniq[order[pos + count]]) + 2) * (count + 1) <= token_budget):
            count += 1
        batch = order[pos:pos + count]
        emb[batch] = collate._embed_sequences([uniq[i] for i in batch]).cpu()
        pos += count
    embeddings = emb[[uidx[s[:1022]] for s in sequences]]

    # --- contig-aware windows ---
    groups = defaultdict(list)
    for i, c in enumerate(orfs.contig):
        groups[c].append(i)
    mapping = []
    for members in groups.values():
        frame = pd.DataFrame({"hit_id": orfs.gene_id.iloc[members].values,
                              "start": starts[members], "end": ends[members],
                              "sequence": [sequences[i] for i in members]})
        _, local = gch.create_overlapping_windows(frame, window_size=64, stride=32)
        mapping.extend([[members[i] if i >= 0 else -1 for i in row] for row in local])

    starts_t, ends_t = torch.tensor(starts), torch.tensor(ends)
    logits = []
    with torch.inference_mode():
        for p in range(0, len(mapping), context_batch):
            idx = torch.tensor(mapping[p:p + context_batch], dtype=torch.long)
            mask = idx >= 0
            safe = idx.clamp(min=0)
            e = embeddings[safe] * mask.unsqueeze(-1)
            s_, e_ = starts_t[safe] * mask, ends_t[safe] * mask
            dist = collate._compute_distance_tensor(s_, e_)
            out = model(e.to(device), dist.to(device), attention_mask=mask.to(device))
            if out.ndim == 3 and out.shape[-1] == 1:
                out = out.squeeze(-1)
            logits.append(out.cpu())
    scores = gch.average_overlapping_scores(torch.cat(logits), mapping, len(orfs))
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(orfs),) or not np.isfinite(scores).all():
        raise ValueError("Invalid GeneCLR scores")

    thr = pd.read_json(pkg / "config.json").to_dict()
    res = pd.DataFrame({"hit_id": orfs.gene_id, "logit_Def": scores})
    res["above_F1_thresh"] = res.logit_Def >= thr["F1"]["GENECLRDF"]
    res["above_FDR_1p_thresh"] = res.logit_Def >= thr["FDR_99"]["GENECLRDF"]
    res["above_FDR_0.1p_thresh"] = res.logit_Def >= thr["FDR_999"]["GENECLRDF"]
    out = Path(workdir) / "raw" / "geneclr"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "geneclr.tsv", sep="\t", index=False, float_format="%.5f")
    (out / "geneclr.done").write_text("ok\n")
    print(f"[geneclr] scored {len(res)} genes", flush=True)
