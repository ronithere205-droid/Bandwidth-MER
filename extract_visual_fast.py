"""
CMU-MOSEI Visual Feature Extraction — Fast h5py direct read
Streams chunks to CSV, no large in-memory list.

FACET42   (35-dim):  one row per FRAME per video → ~6.6M rows, ~200 MB
OpenFace2 (713-dim): mean-pooled per VIDEO        → 3,837 rows, ~20 MB
                     (raw frame-level would be ~100 GB CSV — impractical)

Output:
  extracted_non_visual_dataset/mosei_visual_facet42.csv
  extracted_non_visual_dataset/mosei_visual_openface2_meanpool.csv
"""
import h5py
import numpy as np
import pandas as pd
import os, time

OUT_DIR = 'D:/CMU_MOSEI_Project/extracted_non_visual_dataset'
os.makedirs(OUT_DIR, exist_ok=True)

SENTINEL = -100.0

# ───────────────────────────────────────────────────────────────
# 1. FACET 4.2 — frame-level (35 features, ~6.6M rows)
# ───────────────────────────────────────────────────────────────
facet_out = os.path.join(OUT_DIR, 'mosei_visual_facet42.csv')
facet_csd = 'D:/CMU_MOSEI_Project/dataset/data/CMU_MOSEI_VisualFacet42.csd'

print('='*65)
print('STEP 1: Extracting FACET 4.2 (frame-level)')
print(f'  Output: {facet_out}')
t0 = time.time()

CHUNK = 200   # videos per batch before flushing to CSV
with h5py.File(facet_csd, 'r') as f:
    feat_key = list(f.keys())[0]           # 'FACET 4.2'
    data_grp = f[feat_key]['data']
    video_ids = list(data_grp.keys())
    n_vids = len(video_ids)
    n_feat = np.array(data_grp[video_ids[0]]['features']).shape[1]
    print(f'  Videos: {n_vids}  |  Feature dim: {n_feat}')

    feat_cols = [f'feat_{j}' for j in range(n_feat)]
    header = ['video_id', 'frame_idx', 'start', 'end'] + feat_cols
    first_write = True
    total_rows = 0

    for i in range(0, n_vids, CHUNK):
        batch_vids = video_ids[i : i + CHUNK]
        rows = []
        for vid in batch_vids:
            feats = np.array(data_grp[vid]['features'], dtype=np.float32)
            intv  = np.array(data_grp[vid]['intervals'], dtype=np.float64)
            # Sanitize
            feats = np.where(feats < SENTINEL, 0.0, feats)
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
            n_frames = len(intv)
            for fi in range(n_frames):
                rows.append([vid, fi,
                             float(intv[fi, 0]),
                             float(intv[fi, 1])]
                            + feats[fi].tolist())

        df = pd.DataFrame(rows, columns=header)
        df.to_csv(facet_out, mode='w' if first_write else 'a',
                  index=False, header=first_write)
        first_write = False
        total_rows += len(df)
        pct = min((i + CHUNK) / n_vids * 100, 100)
        elapsed = time.time() - t0
        print(f'  FACET42: {min(i+CHUNK, n_vids)}/{n_vids} videos ({pct:.0f}%)  '
              f'rows={total_rows:,}  elapsed={elapsed:.0f}s')

size_mb = os.path.getsize(facet_out) / 1e6
print(f'\nFACET42 done! Rows={total_rows:,}  Size={size_mb:.1f} MB  '
      f'Time={time.time()-t0:.0f}s')

# ───────────────────────────────────────────────────────────────
# 2. OpenFace 2 — mean-pooled per video (713 features)
#    Raw frame-level would be ~100 GB — mean-pool is standard for emotion tasks
# ───────────────────────────────────────────────────────────────
of_out = os.path.join(OUT_DIR, 'mosei_visual_openface2_meanpool.csv')
of_csd = 'D:/CMU_MOSEI_Project/dataset/data/CMU_MOSEI_OpenFace2.csd'

print('\n' + '='*65)
print('STEP 2: Extracting OpenFace 2 (mean-pooled per video, 713-dim)')
print(f'  Output: {of_out}')
t1 = time.time()

CHUNK2 = 500
with h5py.File(of_csd, 'r') as f:
    feat_key = list(f.keys())[0]           # 'OpenFace_2'
    data_grp = f[feat_key]['data']
    video_ids = list(data_grp.keys())
    n_vids = len(video_ids)
    n_feat = np.array(data_grp[video_ids[0]]['features']).shape[1]
    print(f'  Videos: {n_vids}  |  Feature dim: {n_feat}')

    feat_cols = [f'feat_{j}' for j in range(n_feat)]
    header = ['video_id', 'n_frames', 'vid_start', 'vid_end'] + feat_cols
    first_write = True
    total_rows = 0

    for i in range(0, n_vids, CHUNK2):
        batch_vids = video_ids[i : i + CHUNK2]
        rows = []
        for vid in batch_vids:
            feats = np.array(data_grp[vid]['features'], dtype=np.float32)
            intv  = np.array(data_grp[vid]['intervals'], dtype=np.float64)
            feats = np.where(feats < SENTINEL, 0.0, feats)
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
            mean_feat = feats.mean(axis=0)
            vid_start = float(intv[0, 0]) if len(intv) > 0 else 0.0
            vid_end   = float(intv[-1, 1]) if len(intv) > 0 else 0.0
            rows.append([vid, len(intv), vid_start, vid_end] + mean_feat.tolist())

        df = pd.DataFrame(rows, columns=header)
        df.to_csv(of_out, mode='w' if first_write else 'a',
                  index=False, header=first_write)
        first_write = False
        total_rows += len(df)
        pct = min((i + CHUNK2) / n_vids * 100, 100)
        elapsed = time.time() - t1
        print(f'  OpenFace2: {min(i+CHUNK2, n_vids)}/{n_vids} videos ({pct:.0f}%)  '
              f'elapsed={elapsed:.0f}s')

size_mb = os.path.getsize(of_out) / 1e6
print(f'\nOpenFace2 done! Rows={total_rows:,}  Size={size_mb:.1f} MB  '
      f'Time={time.time()-t1:.0f}s')

print('\n\nAll visual features extracted!')
print(f'FACET42 (frame-level)  : {facet_out}')
print(f'OpenFace2 (mean-pooled): {of_out}')
