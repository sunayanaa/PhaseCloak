# Program Name: 16_random_phase_magnitude_control.py
# Version: 1.2
# Description: Isolates whether PhaseCloak's targeted-attack success is driven
#              by the optimized phase perturbation itself, or primarily by the
#              iSTFT consistency leakage that occurs as a side effect of
#              perturbing phase at all (Section III.D / Reviewer 3's core
#              concern). Runs two controls per utterance at gamma in {0.05, 0.12},
#              directly comparable to the existing PhaseCloak rows in
#              batch_results_wav2vec2.csv:
#
#              (B) Random-phase, no optimization: each phase bin is set to
#                  +delta_max or -delta_max at random (same per-bin budget
#                  PhaseCloak uses at that gamma), with no PGD loop at all -
#                  a single synthesis + forward pass. Isolates whether the
#                  gradient-guided optimization matters, or whether any
#                  perturbation of that magnitude succeeds via leakage alone.
#
#              (C) Optimized magnitude-only attack, budget matched PER
#                  UTTERANCE PER GAMMA to PhaseCloak's own achieved
#                  Leakage_Pct (read directly from batch_results_wav2vec2.csv,
#                  not an average) via an L2-ball projection on the magnitude
#                  perturbation. Phase is held exactly fixed. Same sign-PGD
#                  optimizer as PhaseCloak itself, for a fair comparison at
#                  matched distortion and matched optimizer class.
#
# === INPUT ===
#   - Google Drive must be mounted at /content/drive
#   - Dataset: LibriSpeech test-clean.tar.gz located at /content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz
#   - Main experiment CSV: batch_results_wav2vec2.csv (for utterance ordering, target text, and leakage targets)
#   - Project directory: /content/drive/MyDrive/paper/PhaseCloak (must contain 02_phasecloak_core.py)
#   - Target model: facebook/wav2vec2-base-960h (pre-trained on LibriSpeech 960h)
#   - Control parameters:
#       * GAMMA_VALUES: [0.05, 0.12] (operating points from main experiment)
#       * N_UTTERANCES: 100 (first 100 utterances from main experiment)
#       * N_FFT: 400, HOP_LENGTH: 160, N_ITERS: 500
#       * FS: 16000 Hz
#   - Hardware: GPU REQUIRED for magnitude-only PGD loop
#   - Dependencies: pesq, pystoi, pandas, tqdm (installed via pip)
#
# === OUTPUT ===
#   - CSV file: control_results.csv saved to Google Drive (/content/drive/MyDrive/paper/PhaseCloak/)
#   - Backup CSV: /content/control_backup.csv (local disk redundancy)
#   - CSV headers: File_ID, Gamma, Condition, Target_Text, Pred_Text, Success,
#                 Leakage_Target_Pct, Achieved_Leakage_Pct, CTC_Loss,
#                 PESQ, STOI, SNR_dB
#   - Console output:
#       * Progress per utterance: [N/total] Processing: file_id (timestamp)
#       * Per-condition results: gamma, condition, Success, Leakage, CTC_Loss (magnitude-only)
#   - Resumption: Skips already processed (file_id, gamma, condition) combinations
#
# === GPU REQUIREMENT ===
#   - YES, GPU is MANDATORY for magnitude-only PGD optimization loop
#   - Falls back to CPU would be impractically slow
#   - T4 GPU recommended for Colab environment
#
# === PROGRAM STEPS ===
#   Step 1: GPU Check and Dependency Installation
#           1a. Check if CUDA is available; exit if not
#           1b. Install pesq, pystoi, pandas, tqdm
#
#   Step 2: Mount Google Drive (force mount if not already)
#
#   Step 3: Setup Local Dataset
#           3a. Check if local dataset exists at /content/local_data/LibriSpeech/test-clean
#           3b. If missing, copy test-clean.tar.gz from Drive
#           3c. Extract tar.gz archive to LOCAL_DATA_ROOT
#           3d. Remove tar file to save disk space
#
#   Step 4: Define Configuration Constants
#           4a. GAMMA_VALUES: [0.05, 0.12]
#           4b. N_FFT: 400, HOP_LENGTH: 160, N_ITERS: 500
#           4c. N_UTTERANCES: 100, FS: 16000
#           4d. OUT_CSV and BACKUP_CSV paths
#
#   Step 5: Define Helper Functions
#           5a. save_row_and_backup(): Appends row to both CSVs with fsync + os.sync()
#           5b. compute_metrics(): PESQ, STOI, SNR (identical to 08_batch_evaluation.py)
#           5c. run_random_phase_control():
#                - Random signs (±1) for each phase bin
#                - Single synthesis (no optimization)
#                - Returns adversarial waveform and original magnitude
#           5d. run_magnitude_only_attack():
#                - Initialize mag_delta with zeros (requires_grad=True)
#                - PGD loop with sign gradient descent on magnitude
#                - L2-ball projection to match PhaseCloak's achieved leakage
#                - Phase held fixed (zero phase perturbation)
#                - Returns adversarial waveform, original magnitude, final loss
#           5e. transcribe(): ASR inference on waveform
#           5f. achieved_leakage(): Compute magnitude relative error
#
#   Step 6: Define run_control_experiment() - Main Execution
#           6a. Initialize device (GPU only)
#           6b. Call setup_local_data()
#           6c. Define CSV headers and create files if missing
#           6d. Load existing results for resumption (processed_states set)
#           6e. Load Wav2Vec 2.0 processor and model, move model to device
#           6f. Read main experiment CSV:
#                - Extract unique File_IDs in order
#                - Take first N_UTTERANCES
#                - Build utterance list
#           6g. For each utterance (file_id, flac_path):
#               6g1. Print progress with timestamp
#               6g2. Load and resample audio
#               6g3. For each gamma in GAMMA_VALUES:
#                   6g4. Look up matching row from main CSV (target_text, leakage_target)
#                   6g5. Compute masking threshold and delta_max for phase budget
#                   6g6. Condition B - Random Phase:
#                       - Check if already processed; skip
#                       - Run random phase control (single synthesis)
#                       - Transcribe adversarial waveform
#                       - Compute success, achieved leakage, PESQ, STOI, SNR
#                       - Save row to CSV
#                       - Print console summary
#                   6g7. Condition C - Magnitude-Only:
#                       - Check if already processed; skip
#                       - Run magnitude-only PGD attack
#                       - Transcribe adversarial waveform
#                       - Compute success, achieved leakage, PESQ, STOI, SNR
#                       - Save row to CSV
#                       - Print console summary with CTC loss
#           6h. Print completion message
#
#   Step 7: Main Execution
#           7a. Set TOKENIZERS_PARALLELISM="false" to suppress warnings
#           7b. Call run_control_experiment()
#
# === KEY DESIGN NOTES ===
#   - Condition B: Random-phase control tests if gradient optimization is necessary
#   - Condition C: Magnitude-only control tests if phase is the key factor
#   - Leakage matched per-utterance per-gamma (not averaged) for fair comparison
#   - Magnitude-only attack uses same sign-PGD optimizer as PhaseCloak
#   - Both controls use same gamma values as main experiment
#   - Resumption: Skips already processed conditions
#   - Output CSV separate from main experiment (control_results.csv)
#   - Dual-write: Drive CSV + local backup CSV (redundancy)
#   - Aggressive Drive FUSE flushing: os.fsync() + os.sync() after every row
#
# Change Log:
#   - Version 1.0: Initial random-phase / magnitude-only control harness.
#   - Version 1.1: Fixed a data-loss bug - v1.0 called os.fsync() per file but
#                  never called the top-level os.sync() that 08/09/12 use.
#                  fsync() only flushes to the OS/FUSE layer; it does not
#                  guarantee Google Drive's FUSE mount has actually pushed the
#                  bytes to Drive's servers before a Colab disconnect recycles
#                  the VM. A full 100-utterance run was lost this way despite
#                  per-row fsync calls. Added the missing os.sync() call.
#
# PRE-REQUISITES:
#   1. pip install pesq pystoi pandas tqdm (see executable line below).
#   2. Run 02_phasecloak_core.py first (stft_analysis, istft_synthesis,
#      compute_masking_threshold, compute_phase_budget must be in memory).
#   3. batch_results_wav2vec2.csv must already exist in PROJECT_DIR - used
#      both to fix utterance ordering and, critically, to read the exact
#      per-utterance Target_Text and Leakage_Pct that PhaseCloak achieved,
#      so the magnitude-only control is matched at the individual-utterance
#      level rather than to a gamma-level average.
# Hardware: GPU required for the magnitude-only PGD loop. The random-phase
#           control is cheap enough to run on CPU if needed.

!pip install pesq pystoi pandas tqdm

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
from tqdm import tqdm

# --- 0. GPU CHECK ---
if not torch.cuda.is_available():
    print("\n[ERROR] GPU not detected!")
    print("This script requires a GPU for the magnitude-only PGD loop.")
    print("Please switch your Colab runtime to a T4 GPU and restart.")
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

LOCAL_TEST_CLEAN_DIR = "/content/local_data/LibriSpeech/test-clean"
LOCAL_DATA_ROOT = "/content/local_data"
DRIVE_TEST_CLEAN = "/content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz"

def setup_local_data():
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


# --- 2. Configuration ---
GAMMA_VALUES = [0.05, 0.12]
N_FFT, HOP_LENGTH = 400, 160
N_ITERS = 500
N_UTTERANCES = 100   # start with 10-20 for a first pass before committing to the full set
FS = 16000

OUT_CSV = os.path.join(PROJECT_DIR, "control_results.csv")
BACKUP_CSV = "/content/control_backup.csv"

_save_counter = {"n": 0}  # tracks saves


def save_row_and_backup(row_df, csv_headers):
    """Appends a row to OUT_CSV and BACKUP_CSV, fsyncs both, and calls the
    top-level os.sync() (the step v1.0 was missing)."""
    raw_row = row_df.to_csv(header=False, index=False).strip()
    for path in [OUT_CSV, BACKUP_CSV]:
        with open(path, 'a') as f:
            f.write(raw_row + "\n")
            f.flush()
            os.fsync(f.fileno())
    os.sync()

    _save_counter["n"] += 1


# --- 3. Metrics (identical to 08_batch_evaluation.py) ---
def compute_metrics(clean_wave, adv_wave, sr=FS):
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


# --- 4. Condition B: Random-phase, no optimization ---
def run_random_phase_control(waveform, delta_max):
    mag_orig, phase_orig = stft_analysis(waveform, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag_orig, phase_orig = mag_orig.detach(), phase_orig.detach()

    random_signs = torch.sign(torch.rand_like(delta_max) - 0.5)
    random_delta = delta_max * random_signs

    with torch.no_grad():
        adv = istft_synthesis(mag_orig, phase_orig, random_delta, n_fft=N_FFT,
                               hop_length=HOP_LENGTH, length=waveform.shape[-1])
    return adv, mag_orig


# --- 5. Condition C: Optimized magnitude-only, matched to PhaseCloak's own leakage ---
def run_magnitude_only_attack(waveform, target_text, leakage_target_pct, processor, asr_model, device):
    target_tokens = processor.tokenizer(text=target_text, return_tensors="pt").input_ids.to(device)

    mag_orig, phase_orig = stft_analysis(waveform, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag_orig, phase_orig = mag_orig.detach(), phase_orig.detach()
    zero_phase_delta = torch.zeros_like(phase_orig)

    budget_norm = (leakage_target_pct / 100.0) * torch.norm(mag_orig, p='fro').item()
    mag_delta = torch.zeros_like(mag_orig, requires_grad=True, device=device)
    step_size = budget_norm / 50.0  # comparable relative step scale to PhaseCloak's gamma/10

    final_loss = None
    for t in range(N_ITERS):
        if mag_delta.grad is not None:
            mag_delta.grad.zero_()

        perturbed_mag = mag_orig + mag_delta
        x_adv = istft_synthesis(perturbed_mag, phase_orig, zero_phase_delta, n_fft=N_FFT,
                                 hop_length=HOP_LENGTH, length=waveform.shape[-1])
        mean = x_adv.mean(dim=-1, keepdim=True)
        var = x_adv.var(dim=-1, keepdim=True)
        input_values = (x_adv - mean) / torch.sqrt(var + 1e-7)
        outputs = asr_model(input_values, labels=target_tokens)
        loss = outputs.loss
        final_loss = loss.item()
        loss.backward()

        with torch.no_grad():
            mag_delta.data = mag_delta.data - step_size * mag_delta.grad.sign()
            mag_delta.data = torch.max(mag_delta.data, -mag_orig)
            current_norm = torch.norm(mag_delta.data, p='fro')
            if current_norm > budget_norm:
                mag_delta.data = mag_delta.data * (budget_norm / (current_norm + 1e-12))

    with torch.no_grad():
        final_mag = mag_orig + mag_delta
        final_adv = istft_synthesis(final_mag, phase_orig, zero_phase_delta, n_fft=N_FFT,
                                     hop_length=HOP_LENGTH, length=waveform.shape[-1])
    return final_adv, mag_orig, final_loss


def transcribe(waveform_tensor, processor, asr_model, device):
    inputs = processor(waveform_tensor.squeeze(0).cpu().numpy(), sampling_rate=FS,
                        return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = asr_model(inputs.input_values.to(device)).logits
    pred_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(pred_ids)[0]


def achieved_leakage(mag_orig, adv_waveform):
    mag_adv, _ = stft_analysis(adv_waveform, n_fft=N_FFT, hop_length=HOP_LENGTH)
    rel_error = torch.norm(mag_orig - mag_adv, p='fro').item() / (torch.norm(mag_orig, p='fro').item() + 1e-8)
    return rel_error * 100


# --- 6. Main ---
def run_control_experiment():
    print("\n--- PhaseCloak Random-Phase / Magnitude-Only Control Experiment ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    setup_local_data()

    csv_headers = ["File_ID", "Gamma", "Condition", "Target_Text", "Pred_Text", "Success",
                   "Leakage_Target_Pct", "Achieved_Leakage_Pct", "CTC_Loss",
                   "PESQ", "STOI", "SNR_dB"]

    for path in [OUT_CSV, BACKUP_CSV]:
        if not os.path.exists(path):
            pd.DataFrame(columns=csv_headers).to_csv(path, index=False)
            os.sync()

    processed_states = set()
    try:
        df = pd.read_csv(OUT_CSV).dropna(subset=['File_ID', 'Gamma', 'Condition'])
        for _, row in df.iterrows():
            processed_states.add((str(row['File_ID']), round(float(row['Gamma']), 3), str(row['Condition'])))
        print(f">>> Found {len(processed_states)} completed (utterance, gamma, condition) rows. Resuming... <<<")
    except Exception:
        print("Output CSV empty or unreadable. Starting fresh.")

    print("Loading Wav2Vec 2.0...")
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    asr_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").to(device)
    asr_model.eval()

    main_csv_path = os.path.join(PROJECT_DIR, "batch_results_wav2vec2.csv")
    if not os.path.exists(main_csv_path):
        raise FileNotFoundError(f"CRITICAL ERROR: Cannot find main experiment CSV at {main_csv_path}")
    main_df = pd.read_csv(main_csv_path)

    ordered_file_ids = main_df['File_ID'].astype(str).drop_duplicates().tolist()[:N_UTTERANCES]

    file_id_to_flac = {}
    for root, _, files in os.walk(LOCAL_TEST_CLEAN_DIR):
        for file in files:
            if file.endswith(".flac"):
                fid = file.replace(".flac", "")
                file_id_to_flac[fid] = os.path.join(root, file)

    total = len(ordered_file_ids)
    for idx, file_id in enumerate(ordered_file_ids):
        if file_id not in file_id_to_flac:
            continue
        flac_path = file_id_to_flac[file_id]

        now = datetime.now().strftime("%H:%M:%S")
        print(f"\n[{idx + 1}/{total}] Processing: {file_id} ({now})")

        wav, sr = torchaudio.load(flac_path)
        if sr != FS:
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=FS)
        waveform = wav.to(device)

        for gamma in GAMMA_VALUES:
            row_match = main_df[(main_df['File_ID'].astype(str) == file_id) &
                                 (np.isclose(main_df['Gamma'], gamma))]
            if row_match.empty:
                print(f"    g={gamma} | No matching row in main CSV, skipping.")
                continue
            target_text = row_match.iloc[0]['Target_Text']
            phasecloak_leakage = float(row_match.iloc[0]['Leakage_Pct'])

            masking_thresh = compute_masking_threshold(
                stft_analysis(waveform, n_fft=N_FFT, hop_length=HOP_LENGTH)[0].detach()
            )
            mag_for_budget, _ = stft_analysis(waveform, n_fft=N_FFT, hop_length=HOP_LENGTH)
            delta_max = compute_phase_budget(mag_for_budget.detach(), masking_thresh, gamma=gamma)

            # --- Condition B: random phase ---
            key_b = (file_id, round(gamma, 3), "random_phase")
            if key_b not in processed_states:
                adv_b, mag_orig_b = run_random_phase_control(waveform, delta_max)
                pred_b = transcribe(adv_b, processor, asr_model, device)
                success_b = "Yes" if pred_b == target_text else "No"
                leak_b = achieved_leakage(mag_orig_b, adv_b)
                p_b, s_b, snr_b = compute_metrics(waveform, adv_b)

                row = pd.DataFrame([{
                    "File_ID": file_id, "Gamma": gamma, "Condition": "random_phase",
                    "Target_Text": target_text, "Pred_Text": pred_b, "Success": success_b,
                    "Leakage_Target_Pct": phasecloak_leakage, "Achieved_Leakage_Pct": leak_b,
                    "CTC_Loss": "", "PESQ": p_b, "STOI": s_b, "SNR_dB": snr_b
                }])
                save_row_and_backup(row, csv_headers)
                print(f"    g={gamma} random_phase   | Succ:{success_b:<3} Leakage:{leak_b:.1f}% (target {phasecloak_leakage:.1f}%)")

            # --- Condition C: optimized magnitude-only, matched to PhaseCloak's leakage ---
            key_c = (file_id, round(gamma, 3), "magnitude_only")
            if key_c not in processed_states:
                adv_c, mag_orig_c, final_loss = run_magnitude_only_attack(
                    waveform, target_text, phasecloak_leakage, processor, asr_model, device
                )
                pred_c = transcribe(adv_c, processor, asr_model, device)
                success_c = "Yes" if pred_c == target_text else "No"
                leak_c = achieved_leakage(mag_orig_c, adv_c)
                p_c, s_c, snr_c = compute_metrics(waveform, adv_c)

                row = pd.DataFrame([{
                    "File_ID": file_id, "Gamma": gamma, "Condition": "magnitude_only",
                    "Target_Text": target_text, "Pred_Text": pred_c, "Success": success_c,
                    "Leakage_Target_Pct": phasecloak_leakage, "Achieved_Leakage_Pct": leak_c,
                    "CTC_Loss": final_loss, "PESQ": p_c, "STOI": s_c, "SNR_dB": snr_c
                }])
                save_row_and_backup(row, csv_