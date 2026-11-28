"""
Task 6.1: Classroom Network-Drop Simulator (Gradio Demo)
Run in Google Colab (after mounting Drive) or locally where checkpoints & CSVs are available.
"""
import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import DistilBertTokenizer, DistilBertModel
import gradio as gr


class TeacherGuidedPromptFusion(nn.Module):
    def __init__(self, audio_dim=74, hidden_dim=128, num_targets=7):
        super().__init__()
        self.text_encoder = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.text_proj = nn.Sequential(
            nn.Linear(768, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(0.2)
        )
        self.audio_encoder = nn.Sequential(
            nn.Linear(audio_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
        )
        self.audio_adapter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.text_gate = nn.Sequential(
            nn.Linear(hidden_dim + 1, 64), nn.ReLU(), nn.Linear(64, hidden_dim), nn.Sigmoid()
        )
        self.audio_gate = nn.Sequential(
            nn.Linear(hidden_dim + 1, 64), nn.ReLU(), nn.Linear(64, hidden_dim), nn.Sigmoid()
        )
        self.prompt_both = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.prompt_text_only = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.prompt_audio_only = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, num_targets)
        )

    def forward_with_details(self, input_ids, attention_mask, audio, has_text, has_audio):
        text_cls = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        h_t = self.text_proj(text_cls)
        h_a = self.audio_encoder(audio)
        t_mask, a_mask = has_text.unsqueeze(1), has_audio.unsqueeze(1)
        g_t = self.text_gate(torch.cat([h_t, t_mask], dim=1)) * t_mask
        g_a = self.audio_gate(torch.cat([h_a, a_mask], dim=1)) * a_mask

        audio_only_flag = (1.0 - t_mask) * a_mask
        h_a_adapted = h_a + audio_only_flag * self.audio_adapter(h_a)

        both_flag = t_mask * a_mask
        text_only_flag = t_mask * (1.0 - a_mask)
        prompt = (
            both_flag * self.prompt_both
            + text_only_flag * self.prompt_text_only
            + audio_only_flag * self.prompt_audio_only
        )
        h_fused = (g_t * h_t) + (g_a * h_a_adapted) + prompt
        preds = self.classifier(h_fused)
        return preds, g_t.mean().item(), g_a.mean().item()


def clean_covarep(arr):
    arr = np.where((arr < -500.0) | (~np.isfinite(arr)), 0.0, arr)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def locate_assets():
    comp = glob.glob("/content/drive/MyDrive/**/mosei_complete_multimodal.csv", recursive=True)
    if comp:
        base_dir = os.path.dirname(comp[0])
        comp_csv = comp[0]
    else:
        base_dir = "."
        comp_csv = "mosei_complete_multimodal.csv"
    ckpt = os.path.join(base_dir, "checkpoints_prompt_distill", "best_student.pt")
    scaler_npz = os.path.join(base_dir, "checkpoints_prompt_distill", "covarep_scaler.npz")
    return comp_csv, ckpt, scaler_npz


COMP_CSV, CKPT_PATH, SCALER_PATH = locate_assets()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
model = TeacherGuidedPromptFusion().to(device)
model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
model.eval()

scaler_data = np.load(SCALER_PATH)
SCALER_MEAN, SCALER_SCALE = scaler_data["mean"], scaler_data["scale"]

df_samples = pd.read_csv(COMP_CSV).tail(200).reset_index(drop=True)
cov_cols = [c for c in df_samples.columns if c.startswith("covarep_")]


def simulate_classroom(sample_idx, network_mode, custom_text):
    row = df_samples.iloc[int(sample_idx)]
    raw_text = custom_text.strip() if custom_text.strip() else str(row["Text"])
    raw_aud = clean_covarep(row[cov_cols].values.astype(np.float32).reshape(1, -1))
    scaled_aud = ((raw_aud - SCALER_MEAN) / SCALER_SCALE).astype(np.float32)

    if network_mode == "Stable Internet (Text + Audio)":
        ht, ha, prompt_name = 1.0, 1.0, "[Text+Audio] Joint Prompt"
        text_in, aud_in = raw_text, scaled_aud
    elif network_mode == "Mic Noise / Low Energy (Text_Only)":
        ht, ha, prompt_name = 1.0, 0.0, "[Text_Only] Text-Anchor Prompt"
        text_in, aud_in = raw_text, np.zeros_like(scaled_aud)
    else:
        ht, ha, prompt_name = 0.0, 1.0, "[Audio_Only] Teacher-Distilled Prompt + Audio Adapter"
        text_in, aud_in = "[MISSING]", scaled_aud

    enc = tokenizer(text_in, truncation=True, padding="max_length", max_length=64, return_tensors="pt")
    with torch.no_grad():
        preds, g_t_val, g_a_val = model.forward_with_details(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device),
            torch.tensor(aud_in, dtype=torch.float32, device=device),
            torch.tensor([ht], dtype=torch.float32, device=device),
            torch.tensor([ha], dtype=torch.float32, device=device),
        )

    score = float(preds[0, 0].cpu().item())
    gt_score = float(row["Sentiment"])
    pred_label = "Positive / Engaged" if score >= 0 else "Negative / Confused-Frustrated"
    gt_label = "Positive / Engaged" if gt_score >= 0 else "Negative / Confused-Frustrated"

    status = (
        f"### Prediction: **{pred_label}** (`{score:+.3f}`)\n"
        f"- **Ground Truth:** {gt_label} (`{gt_score:+.3f}`)\n"
        f"- **Active Prompt:** `{prompt_name}`\n"
        f"- **Mean Gate Weights:** Text Gate $g_t$ = `{g_t_val:.3f}` | Audio Gate $g_a$ = `{g_a_val:.3f}`\n"
        f"- **Transcript Seen by Model:** `{text_in}`"
    )
    return status


with gr.Blocks(title="Bandwidth-MER: Classroom Network-Drop Simulator") as demo:
    gr.Markdown("# Bandwidth-Aware MER: Online Classroom Network-Drop Simulator")
    gr.Markdown(
        "Simulates student affect recognition under unstable internet using **TeacherGuidedPromptFusion** "
        "(CMU-MOSEI, 81.06% MNAR Accuracy | 71.82% Audio_Only)."
    )
    with gr.Row():
        sample_slider = gr.Slider(0, len(df_samples) - 1, value=0, step=1, label="Select CMU-MOSEI Test Utterance Index")
        mode_radio = gr.Radio(
            [
                "Stable Internet (Text + Audio)",
                "Mic Noise / Low Energy (Text_Only)",
                "ASR / Bandwidth Drop (Audio_Only)",
            ],
            value="Stable Internet (Text + Audio)",
            label="Simulated Network Condition",
        )
    custom_txt = gr.Textbox(label="Optional Custom Utterance Text (leave blank to use dataset utterance)", placeholder="Type a student comment or leave blank...")
    run_btn = gr.Button("Run Bandwidth-Aware Inference", variant="primary")
    out_md = gr.Markdown()

    run_btn.click(simulate_classroom, inputs=[sample_slider, mode_radio, custom_txt], outputs=out_md)

if __name__ == "__main__":
    demo.launch(share=True)
