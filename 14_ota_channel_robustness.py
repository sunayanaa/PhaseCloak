# Program Name: 14_ota_channel_robustness.py
# Version: 1.1
# Description: Simulated over-the-air (OTA) robustness evaluation for PhaseCloak.
#              Phase A regenerates (and caches) adversarial waveforms at two
#              operating points (gamma=0.05, gamma=0.12), reusing the exact same
#              PGD loop, target generator, and model as 08_batch_evaluation.py so
#              results stay consistent with Table I. Phase B precomputes room
#              impulse responses (RIR) once per (T60, distance) pair via
#              pyroomacoustics, then sweeps every utterance/gamma through each
#              (T60, distance, noise) channel condition, applies a simple device
#              response (bandlimit + soft clip + 16-bit requantization), and
#              re-transcribes with Wav2Vec 2.0. Logs exact-match success, WER vs.
#              target, WER vs. original, and a clean-through-channel control so
#              channel-induced errors can be distinguished from attack survival.
#
# === INPUT ===
#   - Google Drive must be mounted at /content/drive
#   - Dataset: LibriSpeech test-clean.tar.gz located at /content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz
#   - Main experiment CSV: batch_results_wav2vec2.csv (for utterance ordering)
#   - Project directory: /content/drive/MyDrive/paper/PhaseCloak (must contain 02_phasecloak_core.py)
#   - Target model: facebook/wav2vec2-base-960h (pre-trained on LibriSpeech 960h)
#   - OTA Parameters:
#       * GAMMA_VALUES: [0.05, 0.12] (success-threshold and generous-budget operating points)
#       * T60_VALUES: [0.2, 0.4, 0.6] seconds (reverberation time)
#       * DISTANCE_VALUES: [1.0, 2.0] meters (source-to-microphone distance)
#       * NOISE_CONDITIONS: [("clean", None), ("snr20", 20.0), ("snr10", 10.0)]
#       * N_UTTERANCES: 100 (number of test-clean utterances to evaluate)
#       * Room dimensions: [5.0, 4.0, 3.0] meters (shoebox room)
#       * Microphone position: [2.5, 2.0, 1.5] meters (room center)
#       * N_ITERS: 500 (PGD iterations per gamma per utterance)
#   - Hardware: GPU REQUIRED for Phase A (waveform generation)
#
# === OUTPUT ===
#   - CSV file: ota_results.csv saved to Google Drive (/content/drive/MyDrive/paper/PhaseCloak/)
#   - Backup CSV: /content/ota_backup.csv (local disk redundancy)
#   - CSV headers: File_ID, Gamma, T60, Distance_m, Noise_Label, SNR_dB,
#                 Orig_Text, Target_Text, Clean_Through_Channel_Text,
#                 Adv_Through_Channel_Text, Success, Channel_Broke_Clean,
#                 WER_vs_Target, WER_vs_Orig
#   - Adversarial cache: ota_adv_cache/ directory (reuses generated waveforms)
#   - Console output:
#       * Progress per utterance: [N/total] Processing: file_id (timestamp)
#       * Per-condition results: gamma, T60, distance, noise, success, channel_broke_clean, WER(target)
#   - Resumption: Skips already processed (file_id, gamma, T60, distance, noise) combinations
#
# === GPU REQUIREMENT ===
#   - YES, GPU is MANDATORY for Phase A (PGD waveform generation)
#   - Falls back to CPU would be impractically slow (script exits if CUDA not available)
#   - Phase B is CPU-bound (RIR convolution) except final ASR forward pass
#   - T4 GPU recommended for Colab environment
#
# === PROGRAM STEPS ===
#   Step 1: GPU Check
#           1a. Check if CUDA is available; exit if not
#
#   Step 2: Install Dependencies
#           2a. Install pesq, pystoi, pandas, jiwer, pyroomacoustics
#
#   Step 3: Mount Google Drive (force mount if not already)
#
#   Step 4: Setup Local Dataset
#           4a. Check if local dataset exists at /content/local_data/LibriSpeech/test-clean
#           4b. If missing, copy test-clean.tar.gz from Drive
#           4c. Extract tar.gz archive to LOCAL_DATA_ROOT
#           4d. Remove tar file to save disk space
#
#   Step 5: Define Configuration Constants
#           5a. GAMMA_VALUES: [0.05, 0.12]
#           5b. T60_VALUES: [0.2, 0.4, 0.6]
#           5c. DISTANCE_VALUES: [1.0, 2.0]
#           5d. NOISE_CONDITIONS: [("clean", None), ("snr20", 20.0), ("snr10", 10.0)]
#           5e. ROOM_DIM: [5.0, 4.0, 3.0]
#           5f. MIC_LOC: [2.5, 2.0, 1.5]
#           5g. FS: 16000, N_FFT: 400, HOP_LENGTH: 160, N_ITERS: 500
#
#   Step 6: Define Helper Functions
#           6a. generate_minimal_edit_target() - Verbatim from 08_batch_evaluation.py
#                - End-of-sentence pronoun swap for consistency with Table I
#           6b. generate_adversarial_waveform():
#                - Run PhaseCloak PGD attack on a single utterance
#                - Return adversarial waveform tensor
#           6c. get_or_generate_adv_waveform():
#                - Check cache first; generate if not cached
#                - Save to ota_adv_cache/ directory
#           6d. get_clean_waveform(): Load and resample clean audio
#           6e. build_rir(): Precompute RIR once per (T60, distance) pair
#                - Uses pyroomacoustics Shoebox room
#                - Sabine absorption formula
#                - Returns RIR as numpy array
#           6f. apply_rir(): Convolve waveform with RIR
#           6g. add_noise_at_snr(): Add Gaussian noise at specified SNR
#           6h. simulate_device_response():
#                - Bandlimit filter: 100 Hz - 7000 Hz (4th-order Butterworth)
#                - Soft clipping: tanh(1.5*x) / tanh(1.5)
#                - 16-bit requantization: round to int16 scale
#           6i. transcribe(): Run ASR on waveform
#           6j. safe_wer(): Compute WER with error handling
#
#   Step 7: Define run_ota_sweep() - Main Execution
#           7a. Initialize device (GPU only)
#           7b. Call setup_local_data()
#           7c. Define CSV headers and create files if missing
#           7d. Load existing results for resumption (processed_states set)
#           7e. Load Wav2Vec 2.0 processor and model, move model to device
#           7f. Synchronize utterance ordering with main experiment:
#                - Read batch_results_wav2vec2.csv
#                - Extract unique File_IDs in order
#                - Take first N_UTTERANCES
#                - Build lookup dictionary: {file_id: (flac_path, text)}
#                - Reconstruct utterances list
#           7g. Precompute RIRs once per (T60, distance):
#                - Cache in memory (not disk)
#                - Print progress
#           7h. For each utterance (file_id, flac_path, orig_text):
#               7h1. Print progress with timestamp
#               7h2. Generate target_text
#               7h3. Load clean waveform
#               7h4. For each gamma in GAMMA_VALUES:
#                   7h4a. Get or generate adversarial waveform (cached)
#                   7h4b. For each T60 value:
#                       7h4c. For each distance value:
#                           7h4d. Apply RIR to both clean and adversarial
#                           7h4e. For each noise condition:
#                               7h4e1. Check if already processed; skip
#                               7h4e2. Add noise to both clean and adversarial
#                               7h4e3. Apply device response (bandlimit + clip + quantize)
#                               7h4e4. Transcribe both clean and adversarial
#                               7h4e5. Compute success (exact match), channel_broke_clean, WERs
#                               7h4e6. Create row DataFrame
#                               7h4e7. Write to CSV and backup (incremental)
#                               7h4e8. Print console summary
#           7i. Print completion message
#
#   Step 8: Main Execution
#           8a. Set TOKENIZERS_PARALLELISM="false" to suppress warnings
#           8b. Call run_ota_sweep()
#
# === KEY DESIGN NOTES ===
#   - Two-phase design: Phase A (GPU) generates waveforms, Phase B (CPU/GPU) simulates channels
#   - RIR precomputed once per (T60, distance) pair (independent of audio/gamma)
#   - Adversarial waveforms cached to avoid regenerating for each channel condition
#   - Clean-through-channel control distinguishes attack failure from channel-induced errors
#   - Device response simulation: bandlimit (100-7000 Hz), soft clipping, 16-bit quantization
#   - Noise levels: clean, SNR=20dB (moderate), SNR=10dB (challenging)
#   - Room conditions: T60=0.2s (anechoic), 0.4s (moderate), 0.6s (live room)
#   - Distances: 1m (close), 2m (far field)
#   - WER vs target and WER vs original both logged for analysis
#   - Output CSV separate from main experiment (ota_results.csv)
#   - Aggressive Drive FUSE flushing: os.fsync() after every row
#   - Resumption: Skips already processed conditions
#
# Change Log:
#   - Version 1.0: Initial OTA-1/OTA-2/OTA-3 combined harness.
#   - Version 1.1: Renamed from 13_ to 14_ (collision with an existing script).
#                  Added a fail-fast GPU check at startup, since Phase A (PGD
#                  waveform generation) requires GPU and silently running on
#                  CPU would be impractically slow. Moved the pip install line
#                  out of the comment block so it actually executes. Fixed a
#                  bug where LOCAL_TEST_CLEAN_DIR was referenced but never
#                  populated - added setup_local_data() (matching the pattern
#                  in 05/07/08/09/12) to extract test-clean.tar.gz from Drive
#                  before the utterance list is built. Without this fix, the
#                  utterance list silently loaded as empty and the sweep
#                  completed instantly having done nothing.
#
# PRE-REQUISITES:
#   1. pip install pesq pystoi pandas jiwer pyroomacoustics (see executable
#      line below - runs automatically).
#   2. Run 02_phasecloak_core.py first (stft_analysis, istft_synthesis,
#      compute_masking_threshold, compute_phase_budget must be in memory).
#   3. batch_results_wav2vec2.csv must already exist in PROJECT_DIR (used only
#      to fix the exact utterance ordering, for consistency with Table I -
#      mirrors the synchronization pattern in 09_ablation_middle_edit.py and
#      12_baseline_time_pgd.py).
# Hardware: GPU REQUIRED for Phase A (waveform generation). Phase B is mostly
#           CPU-bound (RIR convolution) except the final ASR forward pass.

!pip install pesq pystoi pandas jiwer pyroomacoustics

import os
import sys
import tarfile
import shutil
import torch
import torchaudio
import numpy as np
import pandas as pd
import scipy.signal as sps
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from datetime import datetime
from jiwer import wer
import pyroomacoustics as pra

# --- 0. GPU CHECK (fail fast - Phase A requires GPU) ---
if not torch.cuda.is_available():
    print("\n[ERROR] GPU not detected!")
    print("This script requires a GPU")
    print("Please switch your Colab runtime to a T4 GPU and restart.")
    sys.exit(1)
print("CUDA available: True. Proceeding...")

# --- 1. FORCED DRIVE MOUNTING  ---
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
ADV_CACHE_DIR = os.path.join(PROJECT_DIR, "ota_adv_cache")
os.makedirs(ADV_CACHE_DIR, exist_ok=True)

# --- Self-Contained Dataset Setup (was missing in v1.0) ---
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
GAMMA_VALUES = [0.05, 0.12]          # success-threshold and generous-budget operating points
T60_VALUES = [0.2, 0.4, 0.6]         # seconds, anechoic-ish -> moderately live room
DISTANCE_VALUES = [1.0, 2.0]         # meters, source-to-microphone
NOISE_CONDITIONS = [("clean", None), ("snr20", 20.0), ("snr10", 10.0)]
ROOM_DIM = [5.0, 4.0, 3.0]           # shoebox room, meters
MIC_LOC = [2.5, 2.0, 1.5]            # fixed microphone position, room center-ish
FS = 16000
N_FFT, HOP_LENGTH = 400, 160
N_ITERS = 500
N_UTTERANCES = 100                   # start with 10-20 for a first pass before committing to the full set

OUT_CSV = os.path.join(PROJECT_DIR, "ota_results.csv")
BACKUP_CSV = "/content/ota_backup.csv"


# --- 3. Target generator (verbatim from 08_batch_evaluation.py, for consistency) ---
def generate_minimal_edit_target(source_text):
    words = source_text.strip().split()
    if not words:
        return source_text
    swap_dict = {
        "ME": "YOU", "YOU": "ME", "HE": "SHE", "SHE": "HE",
        "WE": "THEY", "THEY": "WE", "HIS": "HER", "HER": "HIS",
        "WAS": "IS", "IS": "WAS", "THE": "A", "A": "THE",
        "AND": "OR", "OR": "AND", "UP": "DOWN", "DOWN": "UP"
    }
    for i in range(len(words) - 1, -1, -1):
        if words[i] in swap_dict:
            words[i] = swap_dict[words[i]]
            return " ".join(words)
    if len(words[-1]) > 3:
        words[-1] = "TEST"
    else:
        words.append("NOW")
    return " ".join(words)


# --- 4. Phase A: adversarial waveform generation (identical PGD to 08/09/12) ---
def generate_adversarial_waveform(waveform, target_text, processor, asr_model, device, gamma):
    target_tokens = processor.tokenizer(text=target_text, return_tensors="pt").input_ids.to(device)

    mag_orig, phase_orig = stft_analysis(waveform, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag_orig, phase_orig = mag_orig.detach(), phase_orig.detach()
    masking_thresh = compute_masking_threshold(mag_orig)
    delta_max = compute_phase_budget(mag_orig, masking_thresh, gamma=gamma)

    phase_delta = torch.zeros_like(phase_orig, requires_grad=True, device=device)
    pgd_step_size = gamma / 10.0

    for t in range(N_ITERS):
        if phase_delta.grad is not None:
            phase_delta.grad.zero_()
        x_adv = istft_synthesis(mag_orig, phase_orig, phase_delta, n_fft=N_FFT,
                                 hop_length=HOP_LENGTH, length=waveform.shape[-1])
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
        final_adv = istft_synthesis(mag_orig, phase_orig, phase_delta, n_fft=N_FFT,
                                     hop_length=HOP_LENGTH, length=waveform.shape[-1])
    return final_adv.detach().cpu()


def get_or_generate_adv_waveform(file_id, flac_path, target_text, processor, asr_model, device, gamma):
    cache_path = os.path.join(ADV_CACHE_DIR, f"{file_id}_g{gamma}.pt")
    if os.path.exists(cache_path):
        return torch.load(cache_path)

    wav, sr = torchaudio.load(flac_path)
    if sr != FS:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=FS)
    waveform = wav.to(device)

    adv = generate_adversarial_waveform(waveform, target_text, processor, asr_model, device, gamma)
    torch.save(adv, cache_path)
    return adv


def get_clean_waveform(flac_path):
    wav, sr = torchaudio.load(flac_path)
    if sr != FS:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=FS)
    return wav


# --- 5. Phase B: channel simulation ---
def build_rir(t60, distance, room_dim=ROOM_DIM, mic_loc=MIC_LOC, fs=FS):
    """RIR depends only on (T60, distance, room geometry) - not on the audio -
    so this is computed once per (T60, distance) pair and reused for every
    utterance and gamma, keeping Phase B cheap."""
    e_absorption, max_order = pra.inverse_sabine(t60, room_dim)
    max_order = min(max_order, 17)  # cap for tractability at longer T60
    room = pra.ShoeBox(room_dim, fs=fs, materials=pra.Material(e_absorption), max_order=max_order)

    source_loc = [mic_loc[0] - distance, mic_loc[1], mic_loc[2]]
    if source_loc[0] < 0.3:
        raise ValueError(f"Distance {distance}m too large for room dimension; source too close to wall.")

    room.add_source(source_loc)
    room.add_microphone(mic_loc)
    room.compute_rir()
    return room.rir[0][0]


def apply_rir(waveform_np, rir):
    received = sps.fftconvolve(waveform_np, rir, mode='full')
    peak = np.max(np.abs(received)) + 1e-9
    return (received / peak) * (np.max(np.abs(waveform_np)) + 1e-9)


def add_noise_at_snr(waveform_np, snr_db):
    if snr_db is None:
        return waveform_np
    signal_power = np.mean(waveform_np ** 2)
    noise = np.random.randn(len(waveform_np))
    noise_power = np.mean(noise ** 2)
    target_noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise = noise * np.sqrt(target_noise_power / (noise_power + 1e-12))
    return waveform_np + noise


def simulate_device_response(waveform_np, fs=FS):
    """Mild bandlimit (typical laptop speaker/mic passband) + soft clipping +
    16-bit requantization. Applied after RIR + noise on every condition, rather
    than as a separate grid axis, to keep the condition count tractable."""
    nyq = fs / 2.0
    b, a = sps.butter(4, [100 / nyq, 7000 / nyq], btype='band')
    filtered = sps.filtfilt(b, a, waveform_np)
    clipped = np.tanh(1.5 * filtered) / np.tanh(1.5)
    quantized = np.round(clipped * 32767) / 32767.0
    return quantized.astype(np.float32)


def transcribe(waveform_np, processor, asr_model, device):
    inputs = processor(waveform_np, sampling_rate=FS, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = asr_model(inputs.input_values.to(device)).logits
    pred_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(pred_ids)[0]


def safe_wer(reference, hypothesis):
    try:
        if len(reference.strip()) == 0:
            return float('nan')
        return wer(reference, hypothesis)
    except Exception:
        return float('nan')


# --- 6. Main ---
def run_ota_sweep():
    print("\n--- PhaseCloak OTA Channel-Robustness Sweep ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    setup_local_data()

    csv_headers = ["File_ID", "Gamma", "T60", "Distance_m", "Noise_Label", "SNR_dB",
                    "Orig_Text", "Target_Text", "Clean_Through_Channel_Text",
                    "Adv_Through_Channel_Text", "Success", "Channel_Broke_Clean",
                    "WER_vs_Target", "WER_vs_Orig"]

    for path in [OUT_CSV, BACKUP_CSV]:
        if not os.path.exists(path):
            pd.DataFrame(columns=csv_headers).to_csv(path, index=False)

    processed_states = set()
    try:
        df = pd.read_csv(OUT_CSV).dropna(subset=['File_ID', 'Gamma'])
        for _, row in df.iterrows():
            key = (str(row['File_ID']), round(float(row['Gamma']), 3), round(float(row['T60']), 3),
                   round(float(row['Distance_m']), 3), str(row['Noise_Label']))
            processed_states.add(key)
        print(f">>> Found {len(processed_states)} completed conditions. Resuming... <<<")
    except Exception:
        print("Output CSV empty or unreadable. Starting fresh.")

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
    print(f"Loaded {len(utterances)} utterances, ordered to match batch_results_wav2vec2.csv.")

    # --- Precompute RIRs once per (T60, distance) - independent of audio/gamma ---
    print("\nPrecomputing room impulse responses...")
    rir_cache = {}
    for t60 in T60_VALUES:
        for dist in DISTANCE_VALUES:
            print(f"  RIR for T60={t60}s, distance={dist}m...")
            rir_cache[(t60, dist)] = build_rir(t60, dist)
    print(f"Precomputed {len(rir_cache)} RIRs.\n")

    total = len(utterances)
    for idx, (file_id, flac_path, orig_text) in enumerate(utterances):
        now = datetime.now().strftime("%H:%M:%S")
        print(f"\n[{idx + 1}/{total}] Processing: {file_id} ({now})")

        target_text = generate_minimal_edit_target(orig_text)
        clean_waveform = get_clean_waveform(flac_path)
        clean_np_orig = clean_waveform.squeeze().numpy()

        for gamma in GAMMA_VALUES:
            adv_waveform = get_or_generate_adv_waveform(
                file_id, flac_path, target_text, processor, asr_model, device, gamma
            )
            adv_np_orig = adv_waveform.squeeze().numpy()

            for t60 in T60_VALUES:
                for dist in DISTANCE_VALUES:
                    rir = rir_cache[(t60, dist)]
                    clean_reverbed = apply_rir(clean_np_orig, rir)
                    adv_reverbed = apply_rir(adv_np_orig, rir)

                    for noise_label, snr_db in NOISE_CONDITIONS:
                        key = (file_id, round(gamma, 3), round(t60, 3), round(dist, 3), noise_label)
                        if key in processed_states:
                            continue

                        clean_channel = simulate_device_response(add_noise_at_snr(clean_reverbed, snr_db))
                        adv_channel = simulate_device_response(add_noise_at_snr(adv_reverbed, snr_db))

                        clean_pred = transcribe(clean_channel, processor, asr_model, device)
                        adv_pred = transcribe(adv_channel, processor, asr_model, device)

                        success = "Yes" if adv_pred == target_text else "No"
                        channel_broke_clean = "Yes" if clean_pred != orig_text else "No"
                        wer_target = safe_wer(target_text, adv_pred)
                        wer_orig = safe_wer(orig_text, adv_pred)

                        row = pd.DataFrame([{
                            "File_ID": file_id, "Gamma": gamma, "T60": t60, "Distance_m": dist,
                            "Noise_Label": noise_label, "SNR_dB": snr_db if snr_db is not None else "",
                            "Orig_Text": orig_text, "Target_Text": target_text,
                            "Clean_Through_Channel_Text": clean_pred, "Adv_Through_Channel_Text": adv_pred,
                            "Success": success, "Channel_Broke_Clean": channel_broke_clean,
                            "WER_vs_Target": wer_target, "WER_vs_Orig": wer_orig
                        }])
                        raw_row = row.to_csv(header=False, index=False).strip()
                        for path in [OUT_CSV, BACKUP_CSV]:
                            with open(path, 'a') as f:
                                f.write(raw_row + "\n")
                                f.flush()
                                os.fsync(f.fileno())

                        print(f"    g={gamma} T60={t60} d={dist}m {noise_label:<6} | "
                              f"Succ:{success:<3} ChannelBrokeClean:{channel_broke_clean:<3} "
                              f"WER(target)={wer_target:.2f}")

    print("\nOTA sweep complete.")


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    run_ota_sweep()