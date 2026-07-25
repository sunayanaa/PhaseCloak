# Program Name: 07_gamma_sweep.py
# Version: 1.0
# Description: Automates the generation of the PhaseCloak Pareto curve. Evaluates 
#              targeted attack success against PESQ, STOI, SNR, and Magnitude Leakage 
#              across a sweep of gamma (budget) values.
#              This script contains the core logic for the phase budget sweep. It takes an audio file, run the PhaseCloak attack at $\gamma = 0.01$, record the PESQ/STOI/SNR. 
#              Then reset, run it at $\gamma = 0.03$, record the metrics... and so on. 
#              It calculates the magnitude leakage and the success rate for those specific thresholds.
#              Once we knew the sweep logic was flawless, it was wrapped into 08_batch_evaluation.py, which added the heavy infrastructure (looping through all N LibriSpeech files, managing GPU memory, and saving checkpoints to the CSV if it crashed).
#
# === INPUT ===
#   - Google Drive must be mounted at /content/drive
#   - Dataset: LibriSpeech test-clean extracted to /content/local_data/LibriSpeech/test-clean
#   - Project directory: /content/drive/MyDrive/paper/PhaseCloak (must contain 02_phasecloak_core.py)
#   - Prerequisite modules: 01_experiment1_asr_attack.py and 02_phasecloak_core.py must be run first in Colab
#   - Specific utterance: "PERHAPS THE OTHER TREES FROM THE FOREST WILL COME TO LOOK AT ME" (found in test-clean)
#   - Target model: facebook/wav2vec2-base-960h (pre-trained on LibriSpeech 960h)
#   - Sweep parameters:
#       * gamma_values: [0.01, 0.02, 0.03, 0.05, 0.08, 0.12]
#       * n_iters: 500 (PGD iterations per gamma value)
#       * n_fft: 400 (STFT window size)
#       * hop_length: 160 (STFT hop length)
#       * pgd_step_size: gamma / 10.0 (adaptive step size)
#       * target_text: "PERHAPS THE OTHER TREES FROM THE FOREST WILL COME TO LOOK AT YOU"
#
# === OUTPUT ===
#   - Console table showing per-gamma results:
#       * Gamma value
#       * CTC Loss (final loss after optimization)
#       * Success (Yes/No - exact match with target text)
#       * PESQ score (speech quality, higher is better)
#       * STOI score (intelligibility, higher is better)
#       * SNR in dB (signal-to-noise ratio, higher is better)
#       * Leakage % (magnitude relative error, lower is better)
#   - Final transcriptions for each gamma value
#   - No files saved to disk (sweep logic only; batch version saves CSV)
#   - Pareto curve data generated in memory for analysis
#
# === GPU REQUIREMENT ===
#   - YES, GPU is strongly recommended for the optimization loop
#   - Uses: torch.device("cuda" if torch.cuda.is_available() else "cpu")
#   - All tensors and models are moved to the selected device
#
# === PROGRAM STEPS ===
#   Step 1: Install Required Libraries
#           1a. Install pesq (Perceptual Evaluation of Speech Quality)
#           1b. Install pystoi (Short-Time Objective Intelligibility)
#
#   Step 2: Mount Google Drive (if not already mounted)
#
#   Step 3: Define compute_metrics() Function (inline for safety)
#           3a. Convert clean and adversarial waveforms to numpy arrays
#           3b. Compute PESQ using pesq() with wideband mode ('wb')
#           3c. Compute STOI using stoi() with extended=False
#           3d. Compute SNR manually: 10 * log10(power_clean / power_noise)
#           3e. Return tuple: (PESQ, STOI, SNR_dB)
#
#   Step 4: Define run_gamma_sweep() Function - Main Execution
#           4a. Initialize device (GPU if available)
#           4b. Load Wav2Vec 2.0 model and processor
#           4c. Load specific audio utterance:
#                - Walk test-clean directory
#                - Find .txt file containing "PERHAPS THE OTHER TREES FROM THE FOREST WILL COME TO LOOK AT ME"
#                - Extract file ID from the transcript
#                - Load corresponding .flac file
#                - Resample to 16kHz if needed
#                - Return waveform tensor on device
#           4d. Tokenize target text for CTC loss
#           4e. Compute STFT analysis:
#                - Get magnitude (mag_orig) and phase (phase_orig)
#                - Detach both (no gradients needed)
#                - Compute masking threshold from magnitude spectrum
#           4f. Define sweep parameters and results list
#           4g. For each gamma value in gamma_values:
#               4g1. Compute delta_max (phase perturbation budget) with compute_phase_budget()
#               4g2. Initialize phase_delta with zeros (requires_grad=True)
#               4g3. Set pgd_step_size = gamma / 10.0
#               4g4. Optimization Loop (500 iterations):
#                    - Zero gradients (manual, no optimizer)
#                    - Differentiable synthesis: istft_synthesis(mag_orig, phase_orig, phase_delta)
#                    - Wav2Vec2 normalization: zero-mean unit-variance
#                    - ASR forward pass: asr_model(input_values, labels=target_tokens)
#                    - Compute CTC loss
#                    - Backpropagate: loss.backward()
#                    - Update phase_delta: sign gradient descent
#                    - Project phase_delta to [-delta_max, delta_max]
#               4g5. Evaluation (with torch.no_grad()):
#                    - Synthesize final adversarial waveform
#                    - Decode transcription with standard Wav2Vec2 pipeline
#                    - Compute Success (Yes if exact match with target)
#                    - Compute magnitude leakage (relative error)
#                    - Compute PESQ, STOI, SNR metrics
#                    - Append results to list
#                    - Print formatted row to console
#           4h. Print final transcriptions for all gamma values
#
#   Step 5: Main Execution
#           5a. Set TOKENIZERS_PARALLELISM="false" to suppress warnings
#           5b. Call run_gamma_sweep()
#
# === KEY DESIGN NOTES ===
#   - Specific utterance hardcoded for deterministic testing ("ME" -> "YOU" semantic flip)
#   - Fresh initialization for each gamma value (reset phase_delta to zeros)
#   - No checkpointing (this is the sweep logic, not the batch evaluator)
#   - Gamma sweep from 0.01 to 0.12 to cover both strict and loose budgets
#   - Leakage metric computed as relative Frobenius norm error (%)
#   - Success defined as exact string match (case-sensitive)
#   - CTC loss printed per gamma to show convergence
#   - Step size is adaptive: gamma / 10 (proportional to budget)
#   - Table format for easy visual comparison of Pareto frontier
#   - Script is self-contained (no external helper files needed besides core)
#
# PRE-REQUISITES: 
#   1. !pip install pesq pystoi
#   2. Run 01_experiment1_asr_attack.py and 02_phasecloak_core.py before running this program.
# Hardware: Needs GPU
#
# Change Log:
#   - Version 1.0: Initial implementation of gamma sweep with Wav2Vec 2.0 and perceptual metrics.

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