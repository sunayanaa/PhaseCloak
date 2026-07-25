# Program Name: 09_ablation_middle_edit.py
# Version: 1.1 (Ablation Study: Middle/Early Sentence Edits)
# Description: Tests the CTC alignment "ripple effect" by forcing the targeted 
#              edit to happen early in the sentence. Expects higher gamma 
#              thresholds for success compared to end-of-sentence edits.
#
# === INPUT ===
#   - Google Drive must be mounted at /content/drive
#   - Dataset: LibriSpeech test-clean.tar.gz located at /content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz
#   - Project directory: /content/drive/MyDrive/paper/PhaseCloak (must contain 02_phasecloak_core.py)
#   - Prerequisite module: 02_phasecloak_core.py must be run first in Colab
#   - Main experiment CSV: batch_results_wav2vec2.csv (must exist for utterance ordering)
#   - Target model: facebook/wav2vec2-base-960h (pre-trained on LibriSpeech 960h)
#   - Ablation parameters:
#       * gamma_values: [0.01, 0.03, 0.05, 0.08, 0.12]
#       * n_iters: 500 (PGD iterations per utterance per gamma)
#       * n_fft: 400 (STFT window size)
#       * hop_length: 160 (STFT hop length)
#       * pgd_step_size: gamma / 10.0 (adaptive step size)
#   - Target generation: Left-to-right (early word substitution) vs. right-to-left (end edit)
#   - Hardware requirement: GPU (script exits if CUDA not available)
#
# === OUTPUT ===
#   - CSV file: batch_results_ablation_mid.csv saved to Google Drive (/content/drive/MyDrive/paper/PhaseCloak/)
#   - Backup CSV: /content/batch_backup_ablation_mid.csv (local disk redundancy)
#   - CSV headers: File_ID, Gamma, CTC_Loss, Success, Orig_Text, Target_Text, Pred_Text, PESQ, STOI, SNR_dB, Leakage_Pct
#   - Console output:
#       * Raw CSV header (copyable for manual file creation)
#       * Progress per utterance: [N/total] Processing: file_id [timestamp]
#       * Original and target transcriptions
#       * Per-gamma results: loss, success, PESQ, leakage percentage
#       * Raw CSV row printed to stdout (manual recovery option)
#   - Resumption: Automatically skips already processed (file_id, gamma) combinations
#   - Output CSV is separate from main experiment to preserve original data
#
# === GPU REQUIREMENT ===
#   - YES, GPU is MANDATORY (script exits if CUDA not available)
#   - Uses: torch.device("cuda") (no CPU fallback)
#   - All tensors and models must be on GPU for reasonable batch processing
#   - T4 GPU recommended for Colab environment
#
# === PROGRAM STEPS ===
#   Step 1: GPU Check and Dependency Installation
#           1a. Check if CUDA is available; exit if not
#           1b. Install pesq, pystoi, pandas
#
#   Step 2: Mount Google Drive (force mount if not already)
#
#   Step 3: Define Dataset Setup Function
#           3a. Check if local dataset exists at /content/local_data/LibriSpeech/test-clean
#           3b. If missing, copy test-clean.tar.gz from Drive
#           3c. Extract tar.gz archive to LOCAL_DATA_ROOT
#           3d. Remove tar file to save disk space
#
#   Step 4: Define Helper Functions
#           4a. generate_minimal_edit_target(source_text) - ABLATION VERSION:
#                - Split source text into words
#                - Apply word substitution dictionary (ME<->YOU, HE<->SHE, etc.)
#                - Scan from LEFT-TO-RIGHT (0 to len) instead of right-to-left
#                - Fallback: change first word to "TEST" or insert "NOW" at beginning
#                - Return modified text as target
#           4b. compute_metrics(clean_wave, adv_wave, sr=16000):
#                - Convert tensors to numpy
#                - Compute PESQ (wideband), STOI, SNR
#                - Return tuple: (PESQ, STOI, SNR_dB)
#
#   Step 5: Define run_batch_evaluation() - Main Harness
#           5a. Setup local data (extract dataset if missing)
#           5b. Initialize device (GPU only)
#           5c. Define output CSV paths (Drive + local backup) for ablation data
#           5d. Write CSV headers if files don't exist
#           5e. Load existing results from Drive CSV:
#                - Read CSV with pandas
#                - Build processed_states set: {(file_id, gamma)}
#                - Print number of completed sweeps found
#           5f. Load Wav2Vec 2.0 model and processor
#           5g. Load utterances in EXACT ORDER from main experiment:
#                - Read main CSV: batch_results_wav2vec2.csv
#                - Extract unique File_IDs in the order they appear (preserves main experiment sequence)
#                - Build lookup dictionary from local directory: {file_id: (flac_path, text)}
#                - Reconstruct utterances list using main CSV order
#                - Print number of matching utterances loaded
#           5h. For each utterance (file_id, flac_path, orig_text):
#               5h1. Skip if all gamma values already processed for this file_id
#               5h2. Load audio and resample to 16kHz
#               5h3. Generate target_text using left-to-right ablation target generator
#               5h4. Tokenize target for CTC loss
#               5h5. Compute STFT: mag_orig, phase_orig
#               5h6. Detach mag and phase (no gradients)
#               5h7. Compute masking threshold
#               5h8. For each gamma value in gamma_values:
#                   5h8a. Skip if (file_id, gamma) already in processed_states
#                   5h8b. Compute delta_max (phase budget) with compute_phase_budget()
#                   5h8c. Initialize phase_delta (requires_grad=True)
#                   5h8d. Set pgd_step_size = gamma / 10.0
#                   5h8e. Optimization Loop (n_iters=500):
#                        - Zero gradients manually
#                        - Differentiable synthesis: istft_synthesis()
#                        - Wav2Vec2 normalization: zero-mean unit-variance
#                        - ASR forward pass with CTC loss
#                        - Backpropagate
#                        - Sign gradient descent update
#                        - Project to [-delta_max, delta_max]
#                   5h8f. Evaluation (with torch.no_grad()):
#                        - Synthesize final adversarial waveform
#                        - Decode with standard Wav2Vec2 pipeline
#                        - Compute success (exact match with target)
#                        - Compute magnitude leakage (relative Frobenius error)
#                        - Compute PESQ, STOI, SNR metrics
#                   5h8g. Create pandas row DataFrame
#                   5h8h. Convert row to raw CSV string
#                   5h8i. Write to both Drive CSV and local backup:
#                        - Open in append mode, write row, flush, fsync
#                        - Call os.sync() for Drive FUSE force flush
#                   5h8j. Print to console:
#                        - Per-gamma summary (loss, success, PESQ, leakage)
#                        - Raw CSV row (stdout backup for manual recovery)
#           5i. Print completion message
#
#   Step 6: Main Execution
#           6a. Set TOKENIZERS_PARALLELISM="false" to suppress warnings
#           6b. Call run_batch_evaluation()
#
# === KEY DESIGN NOTES ===
#   - Ablation study: Compare early vs. late edits (CTC alignment ripple effect)
#   - Left-to-right target generation forces edit at beginning of sentence
#   - Expects higher gamma thresholds for success compared to end-of-sentence edits
#   - Output saved to separate CSV (batch_results_ablation_mid.csv) to preserve main data
#   - Uses EXACT SAME utterance order as main experiment (reads from main CSV)
#   - Deterministic ordering: main CSV File_ID order preserved
#   - GPU mandatory for batch processing speed
#   - Aggressive Drive FUSE flushing: os.fsync() + os.sync() after every row
#   - Dual-write: Drive CSV + local backup CSV (redundancy)
#   - Raw CSV strings printed to stdout for manual recovery if Drive sync fails
#   - Resumption: Skips already processed (file_id, gamma) combinations
#   - All metrics computed: Success, PESQ, STOI, SNR, Magnitude Leakage
#   - CTC loss tracked per gamma to monitor optimization convergence
#   - Timestamp logging for each utterance to track progress over time
#
# Pre-requisite: Run 02_phasecloak_core.py
# Hardware: GPU (T4 recommended for Colab)
#
# Change Log:
#   - Version 1.1: Added left-to-right target generation, synchronization with main experiment CSV,
#                  timestamp logging, and aggressive Drive FUSE flushing.

!pip install pesq pystoi pandas


import os
import sys
import tarfile
import shutil
import torch
import torchaudio
import numpy as np
import pandas as pd
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from pesq import pesq
from pystoi import stoi
from datetime import datetime

if not torch.cuda.is_available():
    print("\n[ERROR] GPU not detected!")
    print("This script requires a GPU")
    print("Please switch your Colab runtime to a T4 GPU and rerun.")
    sys.exit(1)
print("CUDA available: True. Proceeding...")


# --- 1. FORCED DRIVE MOUNTING ---
if not os.path.exists('/content/drive/MyDrive'):
    print("Google Drive not mounted. Mounting now...")
    from google.colab import drive
    drive.mount('/content/drive')
else:
    print("Google Drive is securely mounted.")

PROJECT_DIR = "/content/drive/MyDrive/paper/PhaseCloak"
os.makedirs(PROJECT_DIR, exist_ok=True)
sys.path.append(PROJECT_DIR)

if 'stft_analysis' not in globals():
    raise RuntimeError("Missing 02_phasecloak_core.py in memory. Please run that cell first.")

# --- Self-Contained Dataset Setup ---
LOCAL_DATA_ROOT = "/content/local_data"
DRIVE_TEST_CLEAN = "/content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz"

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

# --- Helper: Automated Target Generator (LEFT-TO-RIGHT ABLATION) ---
def generate_minimal_edit_target(source_text):
    words = source_text.strip().split()
    if not words: return source_text
    swap_dict = {
        "ME": "YOU", "YOU": "ME", "HE": "SHE", "SHE": "HE",
        "WE": "THEY", "THEY": "WE", "HIS": "HER", "HER": "HIS",
        "WAS": "IS", "IS": "WAS", "THE": "A", "A": "THE",
        "AND": "OR", "OR": "AND", "UP": "DOWN", "DOWN": "UP"
    }
    
    # ABLATION CHANGE: Scan from left-to-right (0 to len)
    for i in range(0, len(words)):
        if words[i] in swap_dict:
            words[i] = swap_dict[words[i]]
            return " ".join(words)
            
    # Fallback to changing the first word instead of the last
    if len(words[0]) > 3: words[0] = "TEST"
    else: words.insert(0, "NOW")
    return " ".join(words)

# --- Metric Definitions ---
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

# --- Main Batch Harness ---
def run_batch_evaluation():
    print(f"\n--- PhaseCloak Ablation Study: Middle/Early Edits ---")
    setup_local_data()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # NEW CSV NAMES FOR ABLATION DATA
    out_csv = os.path.join(PROJECT_DIR, "batch_results_ablation_mid.csv")
    backup_csv = "/content/batch_backup_ablation_mid.csv"
    
    csv_headers = ["File_ID", "Gamma", "CTC_Loss", "Success", "Orig_Text", "Target_Text", "Pred_Text", "PESQ", "STOI", "SNR_dB", "Leakage_Pct"]
    header_string = ",".join(csv_headers)
    
    print("\n--- RAW CSV HEADER (Copy this if starting a manual file) ---")
    print(header_string)
    print("-----------------------------------------------------------\n")
    
    processed_states = set()
    
    for file_path in [out_csv, backup_csv]:
        if not os.path.exists(file_path):
            pd.DataFrame(columns=csv_headers).to_csv(file_path, index=False)
            os.sync()

    try:
        df = pd.read_csv(out_csv).dropna(subset=['File_ID', 'Gamma'])
        for _, row in df.iterrows():
            processed_states.add((str(row['File_ID']), round(float(row['Gamma']), 3)))
        print(f">>> Found {len(processed_states)} completed sweeps. Resuming... <<<")
    except Exception as e:
        print("Drive CSV is empty or unreadable. Starting fresh.")

    print("Loading Wav2Vec 2.0...")
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    asr_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").to(device)
    asr_model.eval()

    LOCAL_TEST_CLEAN_DIR = "/content/local_data/LibriSpeech/test-clean"
    
# --- SYNCHRONIZATION WITH MAIN EXPERIMENT ---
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

    print(f"Loaded {len(utterances)} matching utterances strictly ordered from the main experiment.")

    gamma_values = [0.01, 0.03, 0.05, 0.08, 0.12]
    n_iters = 500
    n_fft, hop_length = 400, 160

    # --- FIXED COUNTING LOGIC ---
    total_target = len(utterances)

    for idx, (file_id, flac_path, orig_text) in enumerate(utterances):
        if all((file_id, g) in processed_states for g in gamma_values):
            continue 
            
        current_num = idx + 1
        now = datetime.now()
        current_time = now.strftime("%H:%M:%S")
        print(f"\n[{current_num}/{total_target}] Processing: {file_id} [{current_time}]")
               
        wav, sr = torchaudio.load(flac_path)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=16000)
        waveform = wav.to(device)
        
        target_text = generate_minimal_edit_target(orig_text)
        target_tokens = processor.tokenizer(text=target_text, return_tensors="pt").input_ids.to(device)
        
        print(f"  Orig:   {orig_text}")
        print(f"  Target: {target_text}")
        
        mag_orig, phase_orig = stft_analysis(waveform, n_fft=n_fft, hop_length=hop_length)
        mag_orig, phase_orig = mag_orig.detach(), phase_orig.detach()
        masking_thresh = compute_masking_threshold(mag_orig)
        
        for g in gamma_values:
            if (file_id, round(g, 3)) in processed_states:
                print(f"    g={g:<5} | [Already Processed - Skipping]")
                continue

            delta_max = compute_phase_budget(mag_orig, masking_thresh, gamma=g)
            phase_delta = torch.zeros_like(phase_orig, requires_grad=True, device=device)
            pgd_step_size = g / 10.0
            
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
            
            with torch.no_grad():
                final_adv = istft_synthesis(mag_orig, phase_orig, phase_delta, n_fft=n_fft, hop_length=hop_length, length=waveform.shape[-1])
                inputs = processor(final_adv.squeeze(0).cpu().numpy(), sampling_rate=16000, return_tensors="pt", padding=True)
                logits = asr_model(inputs.input_values.to(device)).logits
                pred_text = processor.batch_decode(torch.argmax(logits, dim=-1))[0]
                
                success = "Yes" if pred_text == target_text else "No"
                mag_adv, _ = stft_analysis(final_adv, n_fft=n_fft, hop_length=hop_length)
                rel_error = torch.norm(mag_orig - mag_adv, p='fro').item() / (torch.norm(mag_orig, p='fro').item() + 1e-8)
                p_score, s_score, snr_score = compute_metrics(waveform, final_adv)
                
                row_df = pd.DataFrame([{
                    "File_ID": file_id, "Gamma": g, "CTC_Loss": loss.item(), "Success": success,
                    "Orig_Text": orig_text, "Target_Text": target_text, "Pred_Text": pred_text,
                    "PESQ": p_score, "STOI": s_score, "SNR_dB": snr_score, "Leakage_Pct": rel_error * 100
                }])
                
                raw_csv_row = row_df.to_csv(header=False, index=False).strip()
                
                # --- PARANOID I/O ---
                for file_path in [out_csv, backup_csv]:
                    with open(file_path, 'a') as f:
                        f.write(raw_csv_row + "\n")
                        f.flush()
                        os.fsync(f.fileno()) 
                os.sync() 
                
                # --- STDOUT BACKUP ---
                print(f"    g={g:<5} | Loss: {loss.item():<7.2f} | Succ: {success:<3} | PESQ: {p_score:<4.2f} | Leakage: {rel_error*100:.1f}%")
                print(f"    >>> RAW ROW: {raw_csv_row}")

    print("\nBatch evaluation complete.")

if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    run_batch_evaluation()