# Program Name: 12_baseline_time_pgd.py
# Version: 1.0
# Description: Time-domain PGD baseline for PhaseCloak comparison. This script
#              uses the test-clean audio, the same Wav2Vec 2.0 model, the same
#              end-of-sentence pronoun swap, and the same evaluation metrics
#              (PESQ, STOI, SNR). Instead of sweeping the phase budget γ,
#              it sweeps the time-domain amplitude budget ε across
#              {0.001, 0.002, 0.005, 0.010, 0.020}.
#
# === INPUT ===
#   - Google Drive must be mounted at /content/drive
#   - Dataset: LibriSpeech test-clean.tar.gz located at /content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz
#   - Main experiment CSV: batch_results_wav2vec2.csv (for utterance ordering)
#   - Project directory: /content/drive/MyDrive/paper/PhaseCloak (must contain 02_phasecloak_core.py)
#   - Target model: facebook/wav2vec2-base-960h (pre-trained on LibriSpeech 960h)
#   - Baseline parameters:
#       * EPSILON_VALUES: [0.001, 0.002, 0.005, 0.010, 0.020] (amplitude budget)
#       * n_iters: 500 (PGD iterations per utterance per epsilon)
#       * step_size: epsilon / 10.0 (adaptive step size)
#       * Audio clip: [-1.0, 1.0] (time-domain amplitude constraint)
#   - Hardware requirement: GPU (script exits if CUDA not available)
#
# === OUTPUT ===
#   - CSV file: batch_results_baseline_time.csv saved to Google Drive (/content/drive/MyDrive/paper/PhaseCloak/)
#   - CSV headers: File_ID, Epsilon, Success (Yes/No), PESQ, STOI, SNR_dB
#   - Console output:
#       * Progress per utterance: [N/total] Processing: file_id (timestamp)
#       * Per-epsilon status: "Running Epsilon=X..." or "Already done! Skipping."
#   - Resumption: Automatically skips already processed (file_id, epsilon) combinations
#   - Output CSV is separate from main phase-based experiments
#
# === GPU REQUIREMENT ===
#   - YES, GPU is MANDATORY (script exits if CUDA not available)
#   - Uses: torch.device("cuda") (no CPU fallback)
#   - All tensors and models must be on GPU for reasonable processing speed
#   - T4 GPU recommended for Colab environment
#
# === PROGRAM STEPS ===
#   Step 1: GPU Check
#           1a. Check if CUDA is available; exit if not
#
#   Step 2: Mount Google Drive (force mount if not already)
#
#   Step 3: Install Dependencies
#           3a. Install pesq, pystoi, pandas
#
#   Step 4: Import Required Libraries
#
#   Step 5: Define Configuration Constants
#           5a. LOCAL_TEST_CLEAN_DIR: Path to extracted dataset
#           5b. OUTPUT_CSV: Path to baseline results CSV
#           5c. EPSILON_VALUES: [0.001, 0.002, 0.005, 0.010, 0.020]
#           5d. TARGET_SR: 16000 Hz
#           5e. LOCAL_DATA_ROOT and DRIVE_TEST_CLEAN: Dataset paths
#
#   Step 6: Define Helper Functions
#           6a. setup_local_data():
#                - Check if local dataset exists
#                - If missing, copy tar.gz from Drive and extract
#           6b. calculate_snr(clean, adversarial):
#                - Compute noise = adversarial - clean
#                - Calculate signal power and noise power
#                - Return SNR in dB (10 * log10(signal_power/noise_power))
#                - Return inf if noise_power == 0
#           6c. generate_minimal_edit_target(processor, original_text):
#                - Split source text into words
#                - Apply pronoun swap dictionary (HIS<->HER, HE<->SHE, etc.)
#                - Scan from right-to-left (end-of-sentence edit)
#                - Fallback: append "NOW" if no substitution found
#                - Return modified text as target
#
#   Step 7: Define run_time_pgd() Function
#           7a. Move waveform and target_ids to device
#           7b. Initialize delta (perturbation) with zeros (requires_grad=True)
#           7c. Set step_size = epsilon / 10.0
#           7d. Optimization Loop (n_iters=500):
#                - Compute adversarial: x_adv = waveform + delta
#                - Clip to [-1.0, 1.0] (amplitude constraint)
#                - Forward pass: model(x_adv).logits
#                - Compute CTC loss (manual, with zero_infinity=True)
#                - Zero gradients, backpropagate
#                - Update delta: subtract step_size * sign(gradient)
#                - Project delta to [-epsilon, epsilon]
#                - Zero gradient for next iteration
#           7e. With torch.no_grad():
#                - Compute final adversarial waveform
#                - Clip to [-1.0, 1.0]
#                - Get final logits and predicted text
#           7f. Return final_adv.cpu(), pred_text
#
#   Step 8: Main Execution
#           8a. Initialize device (GPU only)
#           8b. Call setup_local_data() to ensure dataset exists
#           8c. Input Validation: Check if test-clean directory exists and is non-empty
#           8d. Load Wav2Vec 2.0 processor and model, move model to device
#           8e. Set model to eval() mode
#           8f. Resumption Logic:
#                - If output CSV exists, load it
#                - Build processed_states set: {(file_id, epsilon)}
#                - Store results list from existing CSV
#           8g. Synchronization with Main Experiment:
#                - Read main CSV: batch_results_wav2vec2.csv
#                - Extract unique File_IDs in the order they appear (preserves sequence)
#                - Build lookup dictionary: {file_id: (flac_path, text)}
#                - Reconstruct utterances list using main CSV order
#           8h. For each utterance (file_id, flac_path, orig_text):
#               8h1. Check if all epsilons already processed; skip if complete
#               8h2. Load audio and resample to 16kHz
#               8h3. Convert to mono if multi-channel (take mean)
#               8h4. Generate target_text using end-of-sentence pronoun swap
#               8h5. For each epsilon in EPSILON_VALUES:
#                   8h5a. Check if (file_id, epsilon) already processed; skip
#                   8h5b. Run time-domain PGD attack with run_time_pgd()
#                   8h5c. Compute Success (Yes/No) based on exact text match
#                   8h5d. Compute PESQ, STOI, SNR metrics
#                   8h5e. Append result to results list
#                   8h5f. Save DataFrame to CSV (incremental)
#                   8h5g. Call os.sync() to flush to Drive
#           8i. Print completion message
#
#   Step 9: Main Guard
#           9a. Call main execution
#
# === KEY DESIGN NOTES ===
#   - Baseline comparison: Time-domain PGD vs. PhaseCloak (phase-only)
#   - Same dataset, model, target generation, and metrics as phase experiment
#   - Sweeps amplitude budget ε instead of phase budget γ for direct comparison
#   - Uses manual CTC loss implementation (not model.loss) for stability
#   - zero_infinity=True prevents NaN loss when CTC alignment fails
#   - Output CSV separate from phase experiments (batch_results_baseline_time.csv)
#   - Uses EXACT SAME utterance order as main experiment (reads from main CSV)
#   - GPU mandatory for batch processing speed
#   - Incremental saving with os.sync() to prevent data loss
#   - Resumption: Skips already processed (file_id, epsilon) combinations
#   - Time-domain perturbation clipped to [-epsilon, epsilon] per sample
#   - Audio clipped to [-1.0, 1.0] after each update (valid audio range)
#   - SNR computed manually (consistent with phase experiment metric)
#
# Hardware: GPU needed
# PRE-Requisite: modules pesq and pystoi.
# Also run 02_phasecloak_core.py first
#
# Change Log:
#   - Version 1.0: Initial implementation of time-domain PGD baseline.


import sys
if not torch.cuda.is_available():
    print("\n[ERROR] GPU not detected!")
    print("This script requires a GPU")
    print("Please switch your Colab runtime to a T4 GPU and rerun.")
    sys.exit(1)
print("CUDA available: True. Proceeding...")


import os

if not os.path.exists('/content/drive/MyDrive'):
    print("Google Drive not mounted. Mounting now...")
    from google.colab import drive
    drive.mount('/content/drive')
else:
    print("Google Drive is securely mounted.")

!pip install pesq pystoi pandas

import torch
import torchaudio
import pandas as pd
import numpy as np
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from pesq import pesq
from pystoi import stoi
from datetime import datetime
import tarfile
import shutil


# --- Configuration ---
LOCAL_TEST_CLEAN_DIR = "/content/local_data/LibriSpeech/test-clean"
OUTPUT_CSV = "/content/drive/MyDrive/paper/PhaseCloak/batch_results_baseline_time.csv"
EPSILON_VALUES = [0.001, 0.002, 0.005, 0.010, 0.020]
TARGET_SR = 16000
LOCAL_DATA_ROOT = "/content/local_data"
DRIVE_TEST_CLEAN = "/content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz"


# --- Helper Functions ---
def setup_local_data():
    LOCAL_TEST_CLEAN_DIR = os.path.join(LOCAL_DATA_ROOT, "LibriSpeech", "test-clean")
    if not os.path.exists(LOCAL_TEST_CLEAN_DIR):
        print("Local dataset missing. Extracting from Drive...")
        os.makedirs(LOCAL_DATA_ROOT, exist_ok=True)
        local_tar_path = os.path.join(LOCAL_DATA_ROOT, "test-clean.tar.gz")
        shutil.copy2(DRIVE_TEST_CLEAN, local_tar_path)
        with tarfile.open(local_tar_path, "r:gz") as tar:
            if hasattr(tarfile, 'data_filter'):
                tar.extractall(path=LOCAL_DATA_ROOT, filter='data')
            else:
                tar.extractall(path=LOCAL_DATA_ROOT)
        os.remove(local_tar_path)
        print("Dataset extracted.")

def calculate_snr(clean, adversarial):
    noise = adversarial - clean
    signal_power = torch.mean(clean ** 2)
    noise_power = torch.mean(noise ** 2)
    if noise_power == 0: return float('inf')
    return 10 * torch.log10(signal_power / noise_power).item()

def generate_minimal_edit_target(processor, original_text):
    words = original_text.split()
    swap_dict = {"HIS": "HER", "HER": "HIS", "HE": "SHE", "SHE": "HE", "MAN": "WOMAN", "WOMAN": "MAN", "THE": "A"}
    for i in range(len(words)-1, -1, -1):
        if words[i] in swap_dict:
            words[i] = swap_dict[words[i]]
            return " ".join(words)
    return original_text + " NOW"

def run_time_pgd(waveform, target_text, processor, model, epsilon, n_iters=500):
    device = model.device
    waveform = waveform.to(device)
    target_ids = processor(text=target_text, return_tensors="pt").input_ids.to(device)
    target_lengths = torch.tensor([target_ids.shape[1]], dtype=torch.long).to(device)
    
    delta = torch.zeros_like(waveform, requires_grad=True, device=device)
    step_size = epsilon / 10.0
    
    for i in range(n_iters):
        x_adv = waveform + delta
        x_adv = torch.clamp(x_adv, -1.0, 1.0)
        
        outputs = model(x_adv).logits
        input_lengths = torch.tensor([outputs.shape[1]], dtype=torch.long).to(device)
        
        loss = torch.nn.functional.ctc_loss(
            outputs.log_softmax(2).transpose(0, 1),
            target_ids,
            input_lengths,
            target_lengths,
            blank=processor.tokenizer.pad_token_id,
            zero_infinity=True
        )
        
        model.zero_grad()
        loss.backward()
        
        with torch.no_grad():
            delta -= step_size * delta.grad.sign()
            delta.clamp_(-epsilon, epsilon)
            delta.grad.zero_()
            
    with torch.no_grad():
        final_adv = waveform + delta
        final_adv = torch.clamp(final_adv, -1.0, 1.0)
        final_logits = model(final_adv).logits
        pred_ids = torch.argmax(final_logits, dim=-1)
        pred_text = processor.batch_decode(pred_ids)[0]
        
    return final_adv.cpu(), pred_text

# --- Main Execution ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    setup_local_data()
    
    # 1. Input Validation
    if not os.path.exists(LOCAL_TEST_CLEAN_DIR) or not os.listdir(LOCAL_TEST_CLEAN_DIR):
        raise FileNotFoundError(f"CRITICAL ERROR: The directory {LOCAL_TEST_CLEAN_DIR} is empty or missing! Please restore the dataset before running.")
    
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").to(device)
    model.eval()
    
    # 2. Resumption Logic
    results = []
    processed_states = set()
    
    if os.path.exists(OUTPUT_CSV):
        print(f"Found existing CSV at {OUTPUT_CSV}. Loading progress...")
        try:
            existing_df = pd.read_csv(OUTPUT_CSV)
            for _, row in existing_df.iterrows():
                # Store a tuple of (File_ID, Epsilon) that we have already finished
                processed_states.add((str(row['File_ID']), float(row['Epsilon'])))
            results = existing_df.to_dict('records')
            print(f"  -> Resuming from {len(results)} previously completed records.")
        except Exception as e:
            print(f"Warning: Could not read existing CSV. Starting fresh. Error: {e}")
            
    # --- 3. SYNCHRONIZATION WITH MAIN EXPERIMENT ---
    MAIN_CSV_PATH = "/content/drive/MyDrive/paper/PhaseCloak/batch_results_wav2vec2.csv"
    if not os.path.exists(MAIN_CSV_PATH):
        raise FileNotFoundError(f"CRITICAL ERROR: Cannot find main experiment CSV at {MAIN_CSV_PATH}")
    
    main_df = pd.read_csv(MAIN_CSV_PATH)
    
    # Extract unique File_IDs in the EXACT ORDER they appear in the CSV
    ordered_file_ids = main_df['File_ID'].astype(str).drop_duplicates().tolist()

    # Build a lookup dictionary from the local directory
    file_id_to_data = {}
    for root, _, files in os.walk(LOCAL_TEST_CLEAN_DIR):
        txt_files = [f for f in files if f.endswith('.txt')]
        for txt_file in txt_files:
            txt_path = os.path.join(root, txt_file)
            with open(txt_path, 'r') as f:
                for line in f:
                    parts = line.strip().split(' ', 1)
                    if len(parts) == 2:
                        file_id, text = parts
                        flac_path = os.path.join(root, f"{file_id}.flac")
                        if os.path.exists(flac_path):
                            file_id_to_data[file_id] = (flac_path, text)

    # Reconstruct the utterances list using the exact sequence from the main CSV
    utterances = []
    for fid in ordered_file_ids:
        if fid in file_id_to_data:
            flac_path, text = file_id_to_data[fid]
            utterances.append((fid, flac_path, text))

    total_target = len(utterances)
    print(f"Loaded {total_target} matching utterances strictly ordered from the main experiment.")
    print("Starting Time-Domain PGD Baseline...")
    
    for idx, (file_id, flac_path, orig_text) in enumerate(utterances):
        now = datetime.now()
        current_time = now.strftime("%H:%M:%S")
        print(f"\n[{idx+1}/{total_target}] Processing: {file_id} ({current_time})")
        
        # Check if ALL epsilons for this file are already done
        if all((file_id, eps) in processed_states for eps in EPSILON_VALUES):
            print("  -> Already processed completely. Skipping.")
            continue
            
        waveform, sr = torchaudio.load(flac_path)
        if sr != TARGET_SR:
            waveform = torchaudio.transforms.Resample(sr, TARGET_SR)(waveform)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        target_text = generate_minimal_edit_target(processor, orig_text)
        
        for eps in EPSILON_VALUES:
            # Check if this specific epsilon for this file is done
            if (file_id, eps) in processed_states:
                print(f"  Running Epsilon={eps}... Already done! Skipping.")
                continue
                
            print(f"  Running Epsilon={eps}...")
            adv_wave, pred_text = run_time_pgd(waveform, target_text, processor, model, eps)
            
            success = "Yes" if pred_text == target_text else "No"
            
            clean_np = waveform.squeeze().numpy()
            adv_np = adv_wave.squeeze().numpy()
            
            try:
                p_score = pesq(TARGET_SR, clean_np, adv_np, 'wb')
            except:
                p_score = np.nan
            try:
                s_score = stoi(clean_np, adv_np, TARGET_SR, extended=False)
            except:
                s_score = np.nan
                
            snr_val = calculate_snr(waveform, adv_wave)
            
            results.append({
                "File_ID": file_id,
                "Epsilon": eps,
                "Success": success,
                "PESQ": p_score,
                "STOI": s_score,
                "SNR_dB": snr_val
            })
            
            # Save incrementally and sync to ensure Drive writes it
            df = pd.DataFrame(results)
            df.to_csv(OUTPUT_CSV, index=False)
            if hasattr(os, 'sync'):
                os.sync()

    print(f"\nBaseline finished! Results saved to {OUTPUT_CSV}")