"""
CMU-MOSEI Visual Feature Extraction
Extracts two visual modalities from .csd files:
  1. VisualFacet42  → mosei_visual_facet42.csv
  2. OpenFace2      → mosei_visual_openface2.csv  (mean-pooled per segment, ~700 MB raw)

Strategy: mean-pool all frames within each video segment → one row per segment
Output columns: video_id, segment_idx, start, end, feat_0, feat_1, ..., feat_N-1
"""
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, 'D:/CMU_MOSEI_Project/CMU-MultimodalSDK')
from mmsdk import mmdatasdk

OUT_DIR = 'D:/CMU_MOSEI_Project/extracted_non_visual_dataset'
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────── helper ───────────────────────────────────────────
def extract_to_csv(csd_path, feature_name, out_csv, sentinel_thresh=-100.0):
    """
    Load a .csd file, mean-pool frames per segment, write CSV.
    sentinel_thresh: replace values below this with 0.0 (audio-style sentinel fix)
    """
    print(f"\n{'='*60}")
    print(f"Extracting: {feature_name}")
    print(f"Source    : {csd_path}")
    print(f"Output    : {out_csv}")
    print(f"{'='*60}")

    ds = mmdatasdk.mmdataset({feature_name: csd_path})
    ds.unify()
    data = ds[feature_name].data

    video_ids = list(data.keys())
    print(f"Total videos: {len(video_ids)}")

    rows = []
    for i, vid in enumerate(video_ids):
        if i % 500 == 0:
            print(f"  Processing {i}/{len(video_ids)} videos...")

        intervals = data[vid]['intervals']   # (N_segs, 2)
        features  = data[vid]['features']    # (N_segs, feat_dim)  OR (N_frames, feat_dim)

        if hasattr(features, '__array__'):
            features = np.array(features, dtype=np.float32)
        else:
            features = np.float32(features)

        # Sanitize sentinels (same fix as audio)
        features = np.where(features < sentinel_thresh, 0.0, features)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        # If more frames than intervals → mean-pool to match interval count
        n_segs = len(intervals)
        if features.shape[0] != n_segs:
            # Chunk frames evenly across segments
            chunks = np.array_split(features, n_segs, axis=0)
            features = np.array([c.mean(axis=0) if len(c) > 0 else np.zeros(features.shape[1])
                                  for c in chunks], dtype=np.float32)

        for seg_idx in range(n_segs):
            start = float(intervals[seg_idx, 0])
            end   = float(intervals[seg_idx, 1])
            feat  = features[seg_idx]
            row   = [vid, seg_idx, start, end] + feat.tolist()
            rows.append(row)

    # Build column names
    n_feat = len(rows[0]) - 4
    feat_cols = [f'feat_{j}' for j in range(n_feat)]
    columns = ['video_id', 'segment_idx', 'start', 'end'] + feat_cols

    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(out_csv, index=False)
    size_mb = os.path.getsize(out_csv) / 1e6
    print(f"\nDone! Rows: {len(df):,}  |  Cols: {len(df.columns)}  |  File: {size_mb:.1f} MB")
    print(f"Saved to: {out_csv}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 1. FACET 42-dim (1.5 GB .csd → ~100-200 MB CSV)
# ══════════════════════════════════════════════════════════════════════════════
facet_csv = os.path.join(OUT_DIR, 'mosei_visual_facet42.csv')
extract_to_csv(
    csd_path='D:/CMU_MOSEI_Project/dataset/data/CMU_MOSEI_VisualFacet42.csd',
    feature_name='FACET 4.2',
    out_csv=facet_csv,
    sentinel_thresh=-100.0
)

# ══════════════════════════════════════════════════════════════════════════════
# 2. OpenFace 2 (15.6 GB .csd → CSV, may be large; mean-pooled per segment)
# ══════════════════════════════════════════════════════════════════════════════
openface_csv = os.path.join(OUT_DIR, 'mosei_visual_openface2.csv')
extract_to_csv(
    csd_path='D:/CMU_MOSEI_Project/dataset/data/CMU_MOSEI_OpenFace2.csd',
    feature_name='OpenFace_2',
    out_csv=openface_csv,
    sentinel_thresh=-100.0
)

print("\n\nAll visual features extracted successfully!")
print(f"FACET42  → {facet_csv}")
print(f"OpenFace2→ {openface_csv}")
