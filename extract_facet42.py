"""
CMU-MOSEI FACET42 Visual Feature Extraction ONLY
Run this first to validate before running OpenFace2.
"""
import sys, os, numpy as np, pandas as pd

sys.path.insert(0, 'D:/CMU_MOSEI_Project/CMU-MultimodalSDK')
from mmsdk import mmdatasdk

OUT_DIR = 'D:/CMU_MOSEI_Project/extracted_non_visual_dataset'
os.makedirs(OUT_DIR, exist_ok=True)

def extract_to_csv(csd_path, feature_name, out_csv, sentinel_thresh=-100.0):
    print(f"\n{'='*60}")
    print(f"Extracting: {feature_name}")
    print(f"Source    : {csd_path}")
    print(f"Output    : {out_csv}")
    print('='*60)

    ds = mmdatasdk.mmdataset({feature_name: csd_path})
    ds.unify()
    data = ds[feature_name].data
    video_ids = list(data.keys())
    print(f"Total videos: {len(video_ids)}")

    rows = []
    for i, vid in enumerate(video_ids):
        if i % 500 == 0:
            print(f"  Processing {i}/{len(video_ids)} videos...")
        intervals = data[vid]['intervals']
        features  = np.array(data[vid]['features'], dtype=np.float32)
        features  = np.where(features < sentinel_thresh, 0.0, features)
        features  = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        n_segs = len(intervals)
        if features.shape[0] != n_segs:
            chunks = np.array_split(features, n_segs, axis=0)
            features = np.array([c.mean(axis=0) if len(c) > 0 else np.zeros(features.shape[1]) for c in chunks], dtype=np.float32)
        for seg_idx in range(n_segs):
            start = float(intervals[seg_idx, 0])
            end   = float(intervals[seg_idx, 1])
            rows.append([vid, seg_idx, start, end] + features[seg_idx].tolist())

    n_feat = len(rows[0]) - 4
    feat_cols = [f'feat_{j}' for j in range(n_feat)]
    df = pd.DataFrame(rows, columns=['video_id','segment_idx','start','end'] + feat_cols)
    df.to_csv(out_csv, index=False)
    size_mb = os.path.getsize(out_csv) / 1e6
    print(f"\nDone! Rows: {len(df):,}  |  Cols: {len(df.columns)}  |  File: {size_mb:.1f} MB")
    print(f"Saved to: {out_csv}")

extract_to_csv(
    csd_path='D:/CMU_MOSEI_Project/dataset/data/CMU_MOSEI_VisualFacet42.csd',
    feature_name='FACET 4.2',
    out_csv=os.path.join(OUT_DIR, 'mosei_visual_facet42.csv'),
    sentinel_thresh=-100.0
)
print("\nFACET42 extraction complete!")
