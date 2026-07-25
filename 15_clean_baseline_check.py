# Program Name: 15_clean_baseline_check.py
# Version: 1.0
# Description: Establishes the exact-match transcription baseline for
#              wav2vec2-base-960h on the same 100 LibriSpeech test-clean
#              utterances used throughout the PhaseCloak experiments, with NO
#              processing applied at all - no RIR, no noise, no device
#              simulation, no attack. This isolates how much of the OTA
#              sweep's "Channel_Broke_Clean" rate is attributable to the
#              simulated channel versus pre-existing model/metric strictness
#              (exact string match is a much harsher bar than WER).
#
# === INPUT ===
#   - Google Drive must be mounted at /content/drive
#   - Dataset: LibriSpeech test-clean.tar.gz located at /content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz
#   - Main experiment CSV: batch_results_wav2vec2.csv (for utterance ordering)
#   - Project directory: /content/drive/MyDrive/paper/PhaseCloak
#   - Target model: facebook/wav2vec2-base-960h (pre-trained on LibriSpeech 960h)
#   - Parameters:
#       * N_UTTERANCES: 100 (first 100 utterances from main experiment)
#       * FS: 16000 Hz (sample rate)
#   - Hardware: GPU optional (100 forward passes, CPU is fine)
#   - Dependencies: jiwer, pandas (installed via pip)
#
# === OUTPUT ===
#   - CSV file: clean_baseline_results.csv saved to Google Drive (/content/drive/MyDrive/paper/PhaseCloak/)
#   - CSV headers: File_ID, Orig_Text, Pred_Text, Exact_Match (Yes/No), WER
#   - Console output:
#       * Per-utterance progress: [N/total] file_id | Exact_Match | WER
#       * For failed exact matches: original and predicted text printed
#   - Summary statistics:
#       * Exact-match rate (percentage and count)
#       * Mean WER (across all utterances)
#       * Median WER (across all utterances)
#   - Console summary with results saved confirmation
#
# === GPU REQUIREMENT ===
#   - GPU is OPTIONAL (100 forward passes with no optimization)
#   - CPU is perfectly fine for inference-only baseline
#   - Uses: torch.device("cuda" if torch.cuda.is_available() else "cpu")
#   - No GPU check enforced (runs on CPU if CUDA unavailable)
#
# === PROGRAM STEPS ===
#   Step 1: Install Dependencies
#           1a. Install jiwer and pandas
#
#   Step 2: Mount Google Drive (force mount if not already)
#
#   Step 3: Define Configuration Constants
#           3a. FS: 16000 Hz
#           3b. N_UTTERANCES: 100
#           3c. OUT_CSV: Path to baseline results CSV
#           3d. LOCAL_TEST_CLEAN_DIR: Path to extracted dataset
#           3e. LOCAL_DATA_ROOT and DRIVE_TEST_CLEAN: Dataset paths
#
#   Step 4: Define setup_local_data() Function
#           4a. Check if local dataset exists at /content/local_data/LibriSpeech/test-clean
#           4b. If missing, copy test-clean.tar.gz from Drive
#           4c. Extract tar.gz archive to LOCAL_DATA_ROOT
#           4d. Remove tar file to save disk space
#
#   Step 5: Define safe_wer() Helper Function
#           5a. Handle empty reference strings
#           5b. Return WER or NaN on error
#
#   Step 6: Define run_clean_baseline() - Main Execution
#           6a. Print header and initialize device
#           6b. Call setup_local_data() to ensure dataset exists
#           6c. Load Wav2Vec 2.0 processor and model, move model to device
#           6d. Set model to eval() mode
#           6e. Synchronize utterance ordering with main experiment:
#                - Read batch_results_wav2vec2.csv
#                - Extract unique File_IDs in the order they appear
#                - Take first N_UTTERANCES
#                - Build lookup dictionary: {file_id: (flac_path, text)}
#                - Reconstruct utterances list
#                - Print total loaded utterances
#           6f. For each utterance (file_id, flac_path, orig_text):
#               6f1. Load audio and resample to 16kHz
#               6f2. Convert to numpy array (mono)
#               6f3. Process with Wav2Vec2 processor
#               6f4. Run ASR inference with torch.no_grad()
#               6f5. Decode predicted IDs to text
#               6f6. Compute exact_match: "Yes" if pred_text == orig_text else "No"
#               6f7. Compute WER with safe_wer()
#               6f8. Append result to results list
#               6f9. Print progress with file_id, exact_match, WER
#               6f10. If exact_match == "No", print original and predicted text
#           6g. Convert results list to pandas DataFrame
#           6h. Save DataFrame to CSV
#           6i. Compute summary statistics:
#                - exact_match_rate: percentage of exact matches
#                - mean_wer: mean WER across all utterances
#                - median_wer: median WER across all utterances
#           6j. Print summary to console
#           6k. Call os.sync() to flush to Drive
#
#   Step 7: Main Execution
#           7a. Set TOKENIZERS_PARALLELISM="false" to suppress warnings
#           7b. Call run_clean_baseline()
#
# === KEY DESIGN NOTES ===
#   - Establishes baseline for exact-match success rate (no processing)
#   - Isolates model/metric strictness from channel-induced errors
#   - WER logged for fine-grained analysis of transcription quality
#   - Failed exact matches print both original and predicted text for debugging
#   - Uses same utterance ordering as main experiment for consistency
#   - Exact string match is intentionally strict (harsher than WER-based success)
#   - Mean and median WER provide robust summary statistics
#   - No adversarial optimization (only inference)
#   - CPU-friendly (no GPU required)
#   - Output CSV separate from main experiment (clean_baseline_results.csv)
#   - Used as reference for interpreting OTA sweep results
#
# PRE-REQUISITES:
#   1. pip install jiwer pandas (see executable line below).
#   2. batch_results_wav2vec2.csv must already exist in PROJECT_DIR (used only
#      to fix the exact utterance ordering, matching every other script).
# Hardware: GPU optional. This is 100 forward passes with no PGD optimization,
#           so CPU is fine if a GPU runtime isn't available.
#
# Change Log:
#   - Version 1.0: Initial baseline check.


!pip install jiwer pandas

import os
import sys
import tarfile
import shutil
import torch
import torchaudio
import pandas as pd
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from jiwer import wer

# --- 1. FORCED DRIVE MOUNTING ---
if not os.path.exists('/content/drive/MyDrive'):
    print("Google Drive not mounted. Mounting now...")
    from google.colab import drive
    drive.mount('/content/drive')
else:
    print("Google Drive is securely mounted.")

PROJECT_DIR = "/content/drive/MyDrive/paper/PhaseCloak"
os.makedirs(PROJECT_DIR, exist_ok=True)

FS = 16000
N_UTTERANCES = 100
OUT_CSV = os.path.join(PROJECT_DIR, "clean_baseline_results.csv")

LOCAL_TEST_CLEAN_DIR = "/content/local_data/LibriSpeech/test-clean"
LOCAL_DATA_ROOT = "/content/local_data"
DRIVE_TEST_CLEAN = "/content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz"

# --- 2. Self-Contained Dataset Setup (same pattern as every other script) ---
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


def safe_wer(reference, hypothesis):
    try:
        if len(reference.strip()) == 0:
            return float('nan')
        return wer(reference, hypothesis)
    except Exception:
        return float('nan')


def run_clean_baseline():
    print("\n--- PhaseCloak Clean Baseline Check (no channel, no attack) ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    setup_local_data()

    print("Loading Wav2Vec 2.0...")
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    asr_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").to(device)
    asr_model.eval()

    # --- Synchronize utterance ordering with the main experiment ---
    main_csv_path = os.path.join(PROJECT_DIR, "batch_results_wav2vec2.csv")
    if not os.path.exists(main_csv_path):
        raise FileNotFoundError(f"CRITICAL ERROR: Cannot find main experiment CSV at {main_csv_path}")
    main_df = pd.read_csv(main_csv_path)
    ordered_file_ids = main_df['File_ID'].astype(str).drop_duplicates().tolist()[:N_UTTERANCES]

    file_id_to_data = {}
    for root, _, files in os.walk(LOCAL_TEST_CLEAN_DIR):
        txt_files = [f for f in files if f.endswith('.txt')]
        for txt_file in txt_files:
            txt_path = os.path.join(root, txt_file)
            with open(txt_path, 'r') as f:
                for line in f:
                    parts = line.strip().split(' ', 1)
                    if len(parts) == 2:
                        fid, text = parts
                        flac_path = os.path.join(root, f"{fid}.flac")
                        if os.path.exists(flac_path):
                            file_id_to_data[fid] = (flac_path, text)

    utterances = [(fid, *file_id_to_data[fid]) for fid in ordered_file_ids if fid in file_id_to_data]
    total = len(utterances)
    print(f"Loaded {total} utterances, ordered to match batch_results_wav2vec2.csv.\n")

    results = []
    for idx, (file_id, flac_path, orig_text) in enumerate(utterances):
        wav, sr = torchaudio.load(flac_path)
        if sr != FS:
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=FS)
        waveform_np = wav.squeeze().numpy()

        inputs = processor(waveform_np, sampling_rate=FS, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = asr_model(inputs.input_values.to(device)).logits
        pred_ids = torch.argmax(logits, dim=-1)
        pred_text = processor.batch_decode(pred_ids)[0]

        exact_match = "Yes" if pred_text == orig_text else "No"
        wer_score = safe_wer(orig_text, pred_text)

        results.append({
            "File_ID": file_id, "Orig_Text": orig_text, "Pred_Text": pred_text,
            "Exact_Match": exact_match, "WER": wer_score
        })

        print(f"[{idx + 1}/{total}] {file_id} | Exact_Match: {exact_match:<3} | WER: {wer_score:.3f}")
        if exact_match == "No":
            print(f"    Orig: {orig_text}")
            print(f"    Pred: {pred_text}")

    df = pd.DataFrame(results)
    df.to_csv(OUT_CSV, index=False)

    exact_match_rate = 100 * (df['Exact_Match'] == 'Yes').mean()
    mean_wer = df['WER'].mean()
    median_wer = df['WER'].median()

    print("\n--- Clean Baseline Summary ---")
    print(f"Exact-match rate (no channel, no attack): {exact_match_rate:.1f}%  ({(df['Exact_Match']=='Yes').sum()}/{total})")
    print(f"Mean WER:   {mean_wer:.4f}")
    print(f"Median WER: {median_wer:.4f}")
    print(f"\nResults saved to {OUT_CSV}")
    os.sync()


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    run_clean_baseline()