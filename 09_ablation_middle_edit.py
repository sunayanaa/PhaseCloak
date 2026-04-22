# Program Name: 09_ablation_middle_edit.py
# Version: 1.1 (Ablation Study: Middle/Early Sentence Edits)
# Description: Tests the CTC alignment "ripple effect" by forcing the targeted 
#              edit to happen early in the sentence. Expects higher gamma 
#              thresholds for success compared to end-of-sentence edits.

# Pre-requisite: Run 02_phasecloak_core.py
# Hardware : GPU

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