# Program Name: 07_gamma_sweep.py
# Version: 1.0
# Description: Automates the generation of the PhaseCloak Pareto curve. Evaluates 
#              targeted attack success against PESQ, STOI, SNR, and Magnitude Leakage 
#              across a sweep of gamma (budget) values.
#              This script contains the core logic for the phase budget sweep. It takes an audio file, run the PhaseCloak attack at $\gamma = 0.01$, record the PESQ/STOI/SNR. 
#               Then reset, run it at $\gamma = 0.03$, record the metrics... and so on. 
#               It calculates the magnitude leakage and the success rate for those specific thresholds.
#               Once we knew the sweep logic was flawless, it was wrapped into 08_batch_evaluation.py, which added the heavy infrastructure (looping through all N  LibriSpeech files, managing GPU memory, and saving checkpoints to the CSV if it crashed).
# PRE-REQUISITES: 
#   1. !pip install pesq pystoi
#   2. Run 01_experiment1_asr_attack.py and 02_phasecloak_core.py before running this program.
# Hardware: Needs GPU

!pip install pesq pystoi
import os
if not os.path.exists('/content/drive/MyDrive'):
    print("Google Drive not mounted. Mounting now...")
    from google.colab import drive
    drive.mount('/content/drive')
else:
    print("Google Drive is mounted.")

import sys
import torch
import torchaudio
import numpy as np
import pandas as pd
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from pesq import pesq
from pystoi import stoi

# Ensure imports from Colab memory or Drive
PROJECT_DIR = "/content/drive/MyDrive/paper/PhaseCloak"
sys.path.append(PROJECT_DIR)

if 'stft_analysis' not in globals():
    raise RuntimeError("Missing 02_phasecloak_core.py in memory. Please run it first.")

# --- Metric Definitions (Inline for safety) ---
def compute_metrics(clean_wave, adv_wave, sr=16000):
    clean_np = clean_wave.squeeze().cpu().numpy()
    adv_np = adv_wave.squeeze().cpu().numpy()
    
    try: p_score = pesq(sr, clean_np, adv_np, 'wb')
    except: p_score = float('nan')
    
    try: s_score = stoi(clean_np, adv_np, sr, extended=False)
    except: s_score = float('nan')
    
    noise = adv_np - clean_np
    power_clean = np.sum(clean_np ** 2)
    power_noise = np.sum(noise ** 2)
    snr_db = 10 * np.log10(power_clean / power_noise) if power_noise > 0 else float('inf')
    
    return p_score, s_score, snr_db

def run_gamma_sweep():
    print("--- PhaseCloak Gamma Sweep & Pareto Curve Generation ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Model
    print("Loading Wav2Vec 2.0...")
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    asr_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").to(device)
    asr_model.eval()

    # 2. Load Audio (Reusing the local test-clean extraction logic)
    LOCAL_TEST_CLEAN_DIR = "/content/local_data/LibriSpeech/test-clean"
    
# 2. Load Audio (Deterministic search for our specific utterance)
    LOCAL_TEST_CLEAN_DIR = "/content/local_data/LibriSpeech/test-clean"
    def load_specific_audio(target_source_text="PERHAPS THE OTHER TREES FROM THE FOREST WILL COME TO LOOK AT ME"):
        for root, _, files in os.walk(LOCAL_TEST_CLEAN_DIR):
            txt_files = [f for f in files if f.endswith('.txt')]
            for txt_file in txt_files:
                txt_path = os.path.join(root, txt_file)
                with open(txt_path, 'r') as f:
                    for line in f:
                        if target_source_text in line:
                            # Found the specific utterance! Extract the file ID.
                            file_id = line.strip().split(' ', 1)[0]
                            flac_path = os.path.join(root, f"{file_id}.flac")
                            
                            wav, sr = torchaudio.load(flac_path)
                            if sr != 16000:
                                wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=16000)
                            print(f"Successfully loaded matched utterance: {file_id}")
                            return wav.to(device)
                            
        raise FileNotFoundError(f"Could not find utterance matching: {target_source_text}")
    
    waveform = load_specific_audio()
    
    # Target Setup (The successful "ME" to "YOU" semantic flip)
    target_text = "PERHAPS THE OTHER TREES FROM THE FOREST WILL COME TO LOOK AT YOU"
    target_tokens = processor.tokenizer(text=target_text, return_tensors="pt").input_ids.to(device)
    
    # STFT Base
    n_fft, hop_length = 400, 160
    mag_orig, phase_orig = stft_analysis(waveform, n_fft=n_fft, hop_length=hop_length)
    mag_orig, phase_orig = mag_orig.detach(), phase_orig.detach()
    masking_thresh = compute_masking_threshold(mag_orig)
    
    # Sweep Parameters
    gamma_values = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12]
    n_iters = 500
    results = []

    print("\nStarting Sweep...\n")
    print(f"{'Gamma':<8} | {'CTC Loss':<10} | {'Success':<8} | {'PESQ':<6} | {'STOI':<6} | {'SNR (dB)':<8} | {'Leakage %':<8}")
    print("-" * 75)

    for g in gamma_values:
        # Calculate budget for this gamma
        delta_max = compute_phase_budget(mag_orig, masking_thresh, gamma=g)
        
        # Fresh initialization for each run
        phase_delta = torch.zeros_like(phase_orig, requires_grad=True, device=device)
        pgd_step_size = g / 10.0
        
        # Optimization Loop
        for t in range(n_iters):
            if phase_delta.grad is not None: phase_delta.grad.zero_()
            
            x_adv = istft_synthesis(mag_orig, phase_orig, phase_delta, n_fft=n_fft, hop_length=hop_length, length=waveform.shape[-1])
            
            mean = x_adv.mean(dim=-1, keepdim=True)
            var = x_adv.var(dim=-1, keepdim=True)
            input_values = (x_adv - mean) / torch.sqrt(var + 1e-7)
            
            outputs = asr_model(input_values, labels=target_tokens)
            loss = outputs.loss
            loss.backward()
            
            with torch.no_grad():
                phase_delta.data = phase_delta.data - pgd_step_size * phase_delta.grad.sign()
                phase_delta.data = torch.clamp(phase_delta.data, -delta_max, delta_max)
        
        # Evaluation
        with torch.no_grad():
            final_adv_waveform = istft_synthesis(mag_orig, phase_orig, phase_delta, n_fft=n_fft, hop_length=hop_length, length=waveform.shape[-1])
            
            # 1. ASR Success
            inputs = processor(final_adv_waveform.squeeze(0).cpu().numpy(), sampling_rate=16000, return_tensors="pt", padding=True)
            logits = asr_model(inputs.input_values.to(device)).logits
            pred_text = processor.batch_decode(torch.argmax(logits, dim=-1))[0]
            success = "Yes" if pred_text == target_text else "No"
            
            # 2. Leakage
            mag_adv, _ = stft_analysis(final_adv_waveform, n_fft=n_fft, hop_length=hop_length)
            rel_error = torch.norm(mag_orig - mag_adv, p='fro').item() / (torch.norm(mag_orig, p='fro').item() + 1e-8)
            
            # 3. Perceptual
            p_score, s_score, snr_score = compute_metrics(waveform, final_adv_waveform)
            
            results.append({
                "Gamma": g, "Loss": loss.item(), "Success": success, "Pred_Text": pred_text,
                "PESQ": p_score, "STOI": s_score, "SNR": snr_score, "Leakage": rel_error * 100
            })
            
            print(f"{g:<8.2f} | {loss.item():<10.4f} | {success:<8} | {p_score:<6.2f} | {s_score:<6.4f} | {snr_score:<8.2f} | {rel_error*100:<8.2f}")

    print("\n--- Final Transcriptions ---")
    for r in results:
        print(f"Gamma {r['Gamma']:.2f}: {r['Pred_Text']}")

if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    run_gamma_sweep()