"""
CMU-MOSEI Segment-Aligned Visual Feature Extraction for Google Colab
-------------------------------------------------------------------
Aligns FACET 4.2 (35-dim) and OpenFace 2 (713-dim) to utterance segments
from CMU_MOSEI_Labels.csd using h5py (low RAM, fast).

Outputs (in D:/CMU_MOSEI_Project/extracted_visual_colab):
  1. mosei_visual_facet42_segments.csv    (~8 MB)
  2. mosei_visual_openface2_segments.csv  (~160 MB)
  3. mosei_labels_segments.csv            (~2 MB)
  4. mosei_visual_colab_ready.npz         (~60-80 MB, fastest for Google Drive + Colab)
"""

import os
import glob
import time
import h5py
import numpy as np
import pandas as pd

# ── Paths (edit only if your files are in a different folder) ─────────────────
DATA_DIR = "D:/CMU_MOSEI_Project/dataset/data"
OUT_DIR  = "D:/CMU_MOSEI_Project/extracted_visual_colab"

LABELS_CSD = os.path.join(DATA_DIR, "CMU_MOSEI_Labels.csd")
FACET_CSD  = os.path.join(DATA_DIR, "CMU_MOSEI_VisualFacet42.csd")
OF2_CSD    = os.path.join(DATA_DIR, "CMU_MOSEI_OpenFace2.csd")

# Only wipe extreme corrupted sentinel values (safe for negative OpenFace2 coords)
EXTREME_SENTINEL = -1e4
# ──────────────────────────────────────────────────────────────────────────────

os.makedirs(OUT_DIR, exist_ok=True)


def find_csd(default_path, pattern):
    if os.path.exists(default_path):
        return default_path
    matches = glob.glob(f"D:/CMU_MOSEI_Project/**/{pattern}", recursive=True)
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Could not find {default_path}. Please place the .csd file in {DATA_DIR} "
        f"or update the path at the top of this script."
    )


def sanitize(arr):
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.where(arr < EXTREME_SENTINEL, 0.0, arr)
    return arr.astype(np.float32)


def load_label_segments(labels_csd):
    print(f"Loading label segments from: {labels_csd}")
    segments = []  # (video_id, segment_idx, start, end, label_vec)
    with h5py.File(labels_csd, "r") as f:
        root_key = list(f.keys())[0]
        data_grp = f[root_key]["data"]
        video_ids = sorted(list(data_grp.keys()))

        for vid in video_ids:
            intv = np.array(data_grp[vid]["intervals"], dtype=np.float64)
            lbls = np.array(data_grp[vid]["features"], dtype=np.float32)
            lbls = sanitize(lbls)
            n = min(len(intv), len(lbls))
            for seg_idx in range(n):
                segments.append((
                    str(vid),
                    seg_idx,
                    float(intv[seg_idx, 0]),
                    float(intv[seg_idx, 1]),
                    lbls[seg_idx]
                ))

    print(f"  Total videos: {len(video_ids):,} | Total utterance segments: {len(segments):,}")
    return segments


def extract_aligned_modality(csd_path, modality_name, segments):
    print(f"\n{'='*65}")
    print(f"Extracting & aligning: {modality_name}")
    print(f"Source: {csd_path}")
    t0 = time.time()

    n_segs = len(segments)
    with h5py.File(csd_path, "r") as f:
        root_key = list(f.keys())[0]
        data_grp = f[root_key]["data"]
        avail_vids = set(data_grp.keys())

        # Determine feature dimension from first available video
        sample_vid = next(iter(avail_vids))
        feat_dim = np.array(data_grp[sample_vid]["features"]).shape[1]
        print(f"  Feature dim: {feat_dim} | Videos in CSD: {len(avail_vids):,}")

        out_matrix = np.zeros((n_segs, feat_dim), dtype=np.float32)
        valid_mask = np.zeros(n_segs, dtype=np.uint8)

        # Group segment indices by video_id so each video is read from disk once
        vid_to_rows = {}
        for row_idx, (vid, _, start, end, _) in enumerate(segments):
            vid_to_rows.setdefault(vid, []).append((row_idx, start, end))

        total_vids = len(vid_to_rows)
        missing_vids = 0
        empty_segs = 0

        for v_i, (vid, seg_list) in enumerate(vid_to_rows.items(), start=1):
            if v_i % 500 == 0 or v_i == total_vids:
                print(f"  Processed {v_i}/{total_vids} videos ({time.time() - t0:.1f}s)")

            if vid not in avail_vids:
                missing_vids += 1
                continue

            f_intv = np.array(data_grp[vid]["intervals"], dtype=np.float64)
            f_feats = np.array(data_grp[vid]["features"], dtype=np.float32)
            n_frames = min(len(f_intv), len(f_feats))

            if n_frames == 0:
                empty_segs += len(seg_list)
                continue

            f_intv = f_intv[:n_frames]
            f_feats = sanitize(f_feats[:n_frames])
            f_starts = f_intv[:, 0]
            f_ends   = f_intv[:, 1]

            for row_idx, seg_start, seg_end in seg_list:
                mask = (f_ends >= seg_start) & (f_starts <= seg_end)
                if np.any(mask):
                    out_matrix[row_idx] = f_feats[mask].mean(axis=0)
                    valid_mask[row_idx] = 1
                else:
                    empty_segs += 1

    print(
        f"  Done in {time.time() - t0:.1f}s | "
        f"Valid segments: {valid_mask.sum():,}/{n_segs:,} | "
        f"Missing videos: {missing_vids} | Empty segments: {empty_segs}"
    )
    return out_matrix, valid_mask


def save_csv(out_path, video_ids, seg_idxs, starts, ends, matrix, prefix="feat"):
    df_meta = pd.DataFrame({
        "video_id": video_ids,
        "segment_idx": seg_idxs,
        "start": starts,
        "end": ends,
    })
    cols = [f"{prefix}_{i}" for i in range(matrix.shape[1])]
    df_feat = pd.DataFrame(matrix, columns=cols)
    df = pd.concat([df_meta, df_feat], axis=1)
    df.to_csv(out_path, index=False)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"  Saved CSV: {out_path} ({size_mb:.1f} MB, shape={df.shape})")


def main():
    labels_path = find_csd(LABELS_CSD, "*Labels*.csd")
    facet_path  = find_csd(FACET_CSD, "*Facet*.csd")
    of2_path    = find_csd(OF2_CSD, "*OpenFace*.csd")

    segments = load_label_segments(labels_path)

    video_ids = np.array([s[0] for s in segments])
    seg_idxs  = np.array([s[1] for s in segments], dtype=np.int32)
    starts    = np.array([s[2] for s in segments], dtype=np.float64)
    ends      = np.array([s[3] for s in segments], dtype=np.float64)
    labels    = np.vstack([s[4] for s in segments]).astype(np.float32)

    facet_mat, facet_valid = extract_aligned_modality(facet_path, "FACET 4.2", segments)
    of2_mat, of2_valid     = extract_aligned_modality(of2_path, "OpenFace 2", segments)

    print("\nSaving outputs for Google Drive / Colab...")
    save_csv(
        os.path.join(OUT_DIR, "mosei_visual_facet42_segments.csv"),
        video_ids, seg_idxs, starts, ends, facet_mat, prefix="feat"
    )
    save_csv(
        os.path.join(OUT_DIR, "mosei_visual_openface2_segments.csv"),
        video_ids, seg_idxs, starts, ends, of2_mat, prefix="feat"
    )
    save_csv(
        os.path.join(OUT_DIR, "mosei_labels_segments.csv"),
        video_ids, seg_idxs, starts, ends, labels, prefix="label"
    )

    # Single compressed NPZ bundle (best for Google Drive upload & Colab loading)
    npz_path = os.path.join(OUT_DIR, "mosei_visual_colab_ready.npz")
    np.savez_compressed(
        npz_path,
        video_id=video_ids,
        segment_idx=seg_idxs,
        start=starts,
        end=ends,
        facet42=facet_mat,
        facet42_valid=facet_valid,
        openface2=of2_mat,
        openface2_valid=of2_valid,
        labels=labels,  # [sentiment, happy, sad, angry, surprised, disgusted, fearful]
    )
    npz_mb = os.path.getsize(npz_path) / 1e6
    print(f"  Saved Colab NPZ: {npz_path} ({npz_mb:.1f} MB)")
    print("\nALL DONE! Upload the files from:", OUT_DIR)


if __name__ == "__main__":
    main()