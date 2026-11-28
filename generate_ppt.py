"""
Generates Bandwidth_MER_Final_Presentation.pptx (16:9 widescreen).
Run:
    pip install python-pptx matplotlib
    python plot_final_results.py
    python generate_ppt.py
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

NAVY = RGBColor(20, 40, 80)
DARK = RGBColor(40, 40, 40)
ACCENT = RGBColor(30, 120, 70)


def add_title_slide(title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tb = slide.shapes.add_textbox(Inches(0.9), Inches(2.0), Inches(11.5), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = NAVY

    tb2 = slide.shapes.add_textbox(Inches(0.9), Inches(4.4), Inches(11.5), Inches(1.5))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.text = subtitle
    p2.font.size = Pt(20)
    p2.font.color.rgb = DARK


def add_bullet_slide(title, bullets):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    htb = slide.shapes.add_textbox(Inches(0.7), Inches(0.45), Inches(12.0), Inches(0.8))
    hp = htb.text_frame.paragraphs[0]
    hp.text = title
    hp.font.size = Pt(28)
    hp.font.bold = True
    hp.font.color.rgb = NAVY

    btb = slide.shapes.add_textbox(Inches(0.8), Inches(1.4), Inches(11.7), Inches(5.6))
    tf = btb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {line}"
        p.font.size = Pt(18)
        p.font.color.rgb = DARK
        p.space_after = Pt(12)


def add_table_slide(title, headers, rows):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    htb = slide.shapes.add_textbox(Inches(0.7), Inches(0.45), Inches(12.0), Inches(0.8))
    hp = htb.text_frame.paragraphs[0]
    hp.text = title
    hp.font.size = Pt(28)
    hp.font.bold = True
    hp.font.color.rgb = NAVY

    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(0.6), Inches(1.5), Inches(12.1), Inches(4.6))
    table = shape.table
    for c, h in enumerate(headers):
        cell = table.cell(0, c)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        for p in cell.text_frame.paragraphs:
            p.font.bold = True
            p.font.size = Pt(14)
            p.font.color.rgb = RGBColor(255, 255, 255)

    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(13)
                p.font.color.rgb = ACCENT if "Proposed" in str(row[0]) else DARK
                if "Proposed" in str(row[0]):
                    p.font.bold = True


# Slide 1: Title
add_title_slide(
    "Bandwidth-Aware MER: Teacher-Guided Prompt Adaptation for Multimodal Affective Computing under Modality Drops",
    "Final Year Minor Project | Dataset: CMU-MOSEI (Complete + MNAR Quality-Driven) | Text + COVAREP Audio",
)

# Slide 2: Problem Statement & Scenario
add_bullet_slide(
    "Problem Statement & Real-World Scenario",
    [
        "Application: Emotion-aware online classrooms (Zoom/Teams), telehealth, and edge affective computing on unstable internet.",
        "Bandwidth drops cause video to freeze/drop first, audio to stutter, and ASR transcriptions to fail intermittently.",
        "Standard multimodal models expect all streams and either fail or misclassify emotions when a modality disappears.",
        "Goal: Maintain accurate emotion/sentiment recognition under realistic Missing Not At Random (MNAR) modality drops without heavy generative overhead.",
    ],
)

# Slide 3: Literature Survey & Gaps
add_bullet_slide(
    "Literature Survey & Identified Gaps",
    [
        "Generative Reconstruction (MMIN 2021; Wu et al. 2026): High compute overhead and hallucinated artifacts on edge devices.",
        "Retrieval-Augmented MER (RAMER 2024; HARDY-MER 2025): Database lookup latency grows with database size.",
        "Prompt Learning (MPLMM, ACL 2024) & Alignment (MissModal, TACL 2023): Lightweight and effective when text is missing (+8–13% Acc).",
        "Gap Addressed: Existing works rely on random dropout (MCAR); we evaluate under quality-driven MNAR drops and combine Mask-Aware Gating + Teacher-Guided Prompt Adaptation.",
    ],
)

# Slide 4: Dataset & MNAR Simulation
add_bullet_slide(
    "Dataset Setup: Complete vs. MNAR Quality-Driven",
    [
        "CMU-MOSEI Non-Visual Benchmark: 23,259 utterances (18,607 Train / 4,652 Test), Text + 74-dim COVAREP Audio.",
        "Dataset 1 (Complete): All utterances with intact Text + Audio (used to train the Stage-1 Teacher Oracle).",
        "Dataset 2 (MNAR Quality-Driven, zero label leakage): 36.16% Text+Audio (1,682), 30.35% Text_Only (1,412 — low energy/high noise), 33.49% Audio_Only (1,558 — ASR failure/low speech rate).",
    ],
)

# Slide 5: Root-Cause Diagnosis & Ablation Story
add_bullet_slide(
    "Diagnosing the Audio_Only Collapse (30.36% -> 71.82%)",
    [
        "LateFusion Baseline: Suffers phantom bias on Text_Only (78.65%) and collapses on Audio_Only (31.02%).",
        "Ablation 1 (MaskAwareGatedFusion): Protects Text_Only (+2.58% -> 81.23%), but Audio_Only collapsed to constant -0.0006 (30.36%) and crashed to NaN at Epoch 10.",
        "Root Cause Found: Raw COVAREP contained 689 unvoiced sentinels (-3.40e+38 / -FLT_MAX), corrupting BatchNorm1d + shared 2e-5 LR stalled audio MLP.",
        "Fixes Applied: COVAREP < -500 filtering + StandardScaler + LayerNorm + grad clipping (1.0) + differential LR (1.5e-5 vs 5e-4).",
    ],
)

# Slide 6: Proposed Architecture
add_bullet_slide(
    "Proposed Architecture: TeacherGuidedPromptFusion",
    [
        "Stage 1 (Frozen Teacher): CleanTeacherFusion trained on Complete Dataset reaches 84.89% Val Accuracy.",
        "Stage 2 (MNAR Student): Combines Mask-Aware Gating + MPLMM-style learnable prompts ([Text+Audio], [Text_Only], [Audio_Only]) + residual Audio Adapter when Text is missing.",
        "4-Part Training Loss: SmoothL1 Regression + Binary Polarity BCE + Teacher Feature Distillation (MSE + Cosine) + Teacher Logit Distillation.",
        "Checkpointing: Saved by Macro-State Accuracy across all 3 modality states so Audio_Only converges cleanly.",
    ],
)

# Slide 7: Quantitative Results Table
add_table_slide(
    "Final Evaluation Results (CMU-MOSEI MNAR Test Set, N=4,652)",
    ["Model", "Overall Acc", "Text+Audio", "Text_Only", "Audio_Only", "Audio_Only F1", "Audio_Only r"],
    [
        ["LateFusion Baseline", "62.94%", "78.42%", "78.65%", "31.02%", "—", "0.2910"],
        ["MaskAwareGatedFusion (Old)", "63.48%", "79.25%", "81.23%", "30.36%", "—", "0.2841"],
        ["TeacherGuidedPromptFusion (Proposed)", "81.06%", "86.39%", "84.92%", "71.82%", "68.46%", "0.3728"],
        ["CleanTeacherFusion (Complete Oracle)", "84.89% (Clean)", "—", "—", "—", "—", "—"],
    ],
)

# Slide 8: Charts Slide (embeds PNG if present)
chart_path = "final_mnar_comparison_charts.png"
if os.path.exists(chart_path):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    htb = slide.shapes.add_textbox(Inches(0.7), Inches(0.35), Inches(12.0), Inches(0.7))
    hp = htb.text_frame.paragraphs[0]
    hp.text = "Visual Comparison: Accuracy & Bias-Invariant Correlation (r)"
    hp.font.size = Pt(26)
    hp.font.bold = True
    hp.font.color.rgb = NAVY
    slide.shapes.add_picture(chart_path, Inches(0.6), Inches(1.2), width=Inches(12.1))
else:
    add_bullet_slide(
        "Visual Comparison: Accuracy & Pearson r",
        [
            "Run 'python plot_final_results.py' before 'python generate_ppt.py' to auto-embed final_mnar_comparison_charts.png here.",
            "Audio_Only beats the 69.64% majority-class baseline (71.82% Acc, 68.46% F1) and improves Pearson r from 0.2841 -> 0.3728.",
        ],
    )

# Slide 9: Demo & Conclusion
add_bullet_slide(
    "Live Demo & Conclusion",
    [
        "Implemented Gradio Classroom Network-Drop Simulator (demo_classroom_app.py) with live toggles for Stable, Mic Noise (Text_Only), and ASR Drop (Audio_Only).",
        "Overall MNAR accuracy improved by +17.58% (63.48% -> 81.06%); Audio_Only improved by +41.46% (30.36% -> 71.82%).",
        "Future Work: Extend to streaming temporal frame-level drops (bandwidth_simulation_engine.py) and re-introduce visual cues under high-bandwidth states.",
    ],
)

out_pptx = "Bandwidth_MER_Final_Presentation.pptx"
prs.save(out_pptx)
print("Saved PowerPoint presentation to:", out_pptx)
