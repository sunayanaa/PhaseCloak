# Program Name: 05_wav2vec2_integration.py
# Version: 1.0
# Description: Single-utterance integration test for PhaseCloak targeting Wav2Vec 2.0.
#              Demonstrates that phase-dependent models (raw waveform input) can be
#              attacked successfully with extremely tight gamma budgets and minimal 
#              magnitude consistency leakage.
#
# === INPUT ===
#   - Google Drive must be mounted at /content/drive
#   - Dataset: LibriSpeech test-clean.tar.gz located at /content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz
#   - Project directory: /content/drive/MyDrive/paper/PhaseCloak (must contain 02_phasecloak_core.py)
#   - Prerequisite module: 02_phasecloak_core.py must be run first in Colab
#   - Single utterance: First .flac file found in test-clean dataset (any speaker/chapter)
#   - Target model: facebook/wav2vec2-base-960h (pre-trained on LibriSpeech 960h)
#   - Hyperparameters:
#       * n_fft: 400 (STFT window size)
#       * hop_length: 160 (STFT hop length)
#       * gamma_strict: 0.05 (tight phase budget to test phase-only attack)
#       * pgd_step_size: 0.005 (gamma_strict / 10.0, proper PGD step)
#       * n_iters: 500 (PGD iterations)
#       * target_text: "PERHAPS THE OTHER TREES FROM THE FOREST WILL COME TO LOOK AT YOU"
#       * Report progress every 20 iterations
#
# === OUTPUT ===
#   - Console output showing:
#       * Original transcription from LibriSpeech
#       * Target transcription (adversarial target text in uppercase)
#       * Per-iteration progress: CTC Loss, Gradient Norm (every 20 iterations)
#       * Final adversarial transcription after attack
#   - Validation checks printed:
#       * Transcription change status (EXACT/PARTIAL/FAIL)
#       * Phase projection enforcement (max_delta_ratio <= 1.0)
#       * Magnitude relative error (consistency leakage, target < 5%)
#   - Perceptual metrics (if 06_experiment2_metrics.py has been run):
#       * PESQ (Perceptual Evaluation of Speech Quality, target > 3.5)
#       * STOI (Short-Time Objective Intelligibility, target > 0.9)
#       * SNR (Signal-to-Noise Ratio, target > 30 dB)
#   - No files saved to disk (all outputs are console-based)
#
# === GPU REQUIREMENT ===
#   - YES, GPU is strongly recommended for gradient computation and ASR model inference
#   - Falls back to CPU if CUDA is unavailable (significantly slower)
#   - Uses: torch.device("cuda" if torch.cuda.is_available() else "cpu")
#   - All tensors and models are moved to the selected device
#
# === PROGRAM STEPS ===
#   Step 1: Mount Google Drive (if not already mounted)
#   Step 2: Dynamic Module Loading
#           2a. Check if functions already in Colab memory (from previous cell execution)
#           2b. If not, load from disk: 02_phasecloak_core.py
#           2c. Import specific functions: stft_analysis, istft_synthesis, 
#               compute_masking_threshold, compute_phase_budget
#   Step 3: Self-Contained Dataset Setup
#           3a. Check if local dataset exists at /content/local_data/LibriSpeech/test-clean
#           3b. If missing, copy test-clean.tar.gz from Drive to local disk
#           3c. Extract tar.gz archive to LOCAL_DATA_ROOT
#           3d. Remove tar file to save disk space
#   Step 4: Load Single Utterance
#           4a. Walk LibriSpeech test-clean directory recursively
#           4b. Find first .flac file
#           4c. Read corresponding .txt transcript (match file ID)
#           4d. Load audio and resample to 16000 Hz if needed
#           4e. Return waveform tensor and original text
#   Step 5: Initialize Wav2Vec 2.0 Model
#           5a. Load Wav2Vec2Processor and Wav2Vec2ForCTC from HuggingFace
#           5b. Move ASR model to device
#           5c. Tokenize target text for CTC loss
#   Step 6: STFT Analysis and Psychoacoustic Budget
#           6a. Compute magnitude (mag) and phase (phase) using stft_analysis()
#           6b. Detach mag and phase (no gradients needed for these)
#           6c. Compute masking threshold from magnitude spectrum
#           6d. Compute delta_max (phase perturbation budget) with gamma_strict=0.05
#   Step 7: PGD Optimization Loop (500 iterations)
#           7a. Initialize phase_delta (requires_grad=True) with zeros
#           7b. For each iteration:
#               7b1. Zero gradients manually (no optimizer used)
#               7b2. Differentiable synthesis: istft_synthesis(mag, phase, phase_delta)
#               7b3. Feature extraction: Wav2Vec2 zero-mean unit-variance normalization
#                     - Compute mean and variance along time dimension
#                     - Normalize: (x - mean) / sqrt(var + epsilon)
#               7b4. ASR forward pass: asr_model(input_values, labels=target_tokens)
#               7b5. Compute CTC loss: outputs.loss
#               7b6. Backpropagate: total_loss.backward()
#               7b7. Update phase_delta with sign gradient and fixed step size (0.005)
#               7b8. Project phase_delta to [-delta_max, delta_max]
#               7b9. Print progress every 20 iterations
#   Step 8: Post-Optimization Validation Checks
#           8a. Synthesize final adversarial waveform with final phase_delta
#           8b. Check 1 - Transcription Change:
#               - Feed final adv waveform to standard Wav2Vec2 processor
#               - Get logits and predicted IDs
#               - Decode with processor.batch_decode()
#               - Print EXACT if matches target, PARTIAL if changed but not exact, FAIL if unchanged
#           8c. Check 2 - Phase Projection Enforcement:
#               - Compute max_delta_ratio = max(|phase_delta| / delta_max)
#               - Print PASS if ratio <= 1.0001 (within numerical tolerance)
#               - Print FAIL if budget exceeded
#           8d. Check 3 - Magnitude Preservation (Consistency Leakage):
#               - Compute STFT of final adversarial waveform
#               - Calculate relative error: ||mag - mag_adv||_F / ||mag||_F
#               - Print PASS if rel_error < 5% (phase-dominated attack)
#               - Print WARN if significant magnitude leakage detected
#   Step 9: Perceptual Metrics (optional, requires 06_experiment2_metrics.py)
#           9a. Attempt to import compute_perceptual_metrics
#           9b. Compute PESQ, STOI, SNR between original and adversarial waveforms
#           9c. Print metrics with target thresholds
#           9d. Handle gracefully if metrics module not found
#
# === KEY DESIGN NOTES ===
#   - Wav2Vec 2.0 processes raw waveforms directly (no mel spectrogram frontend)
#   - Feature normalization replicates HF's zero-mean unit-variance mathematically
#   - CTC loss used instead of cross-entropy (Wav2Vec 2.0 is CTC-based)
#   - Target text tokenized with processor.tokenizer (uppercase vocabulary)
#   - Gamma_strict=0.05 demonstrates attack works with very tight phase budget
#   - Sign-PGD used with fixed step size (no optimizer, manual update)
#   - Perceptual metrics computed if available (cross-check with experiment 2)
#   - Module loading checks memory first to avoid re-importing in Colab environment
#   - Robust transcript reader matches file ID to ensure correct original text
#
# PRE-REQUISITES: run 02_phasecloak_core.py before running this program.
#
# Change Log:
#   - Version 1.0: Initial implementation for Wav2Vec 2.0 base architecture using CTC loss.

import os
import sys
import tarfile
import shutil
import torch
import torchaudio
import importlib.util
from google.colab import drive
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

# Mount Google Drive
if not os.path.exists('/content/drive/MyDrive'):
    print("Google Drive not mounted. Mounting now...")
    from google.colab import drive
    drive.mount('/content/drive')
else:
    print("Google Drive is mounted.")

PROJECT_DIR = "/content/drive/MyDrive/paper/PhaseCloak"
sys.path.append(PROJECT_DIR)

# --- Dynamic Module Loading ---
if 'stft_analysis' in globals():
    print("Core modules found in active Colab memory. Skipping disk import.")
else:
    print("Core modules not in memory. Attempting to load from Google Drive...")
    def load_module_from_file(module_name, file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Missing file: {file_path}")
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module

    try:
        pc_core = load_module_from_file("phasecloak_core", os.path.join(PROJECT_DIR, "02_phasecloak_core.py"))
        stft_analysis = pc_core.stft_analysis
        istft_synthesis = pc_core.istft_synthesis
        compute_masking_threshold = pc_core.compute_masking_threshold
        compute_phase_budget = pc_core.compute_phase_budget
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Failed to load custom modules: {e}")
        raise RuntimeError("Missing 02_phasecloak_core.py.")

# --- Self-Contained Dataset Setup ---
LOCAL_DATA_ROOT = "/content/local_data"
LOCAL_TEST_CLEAN_DIR = os.path.join(LOCAL_DATA_ROOT, "LibriSpeech", "test-clean")
DRIVE_TEST_CLEAN = "/content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz"

def setup_local_data():
    if not os.path.exists(LOCAL_TEST_CLEAN_DIR):
        print("Local dataset missing. Copying from Drive...")
        os.makedirs(LOCAL_DATA_ROOT, exist_ok=True)
        local_tar_path = os.path.join(LOCAL_DATA_ROOT, "test-clean.tar.gz")
        shutil.copy2(DRIVE_TEST_CLEAN, local_tar_path)
        with tarfile.open(local_tar_path, "r:gz") as tar:
            if hasattr(tarfile, 'data_filter'):
                tar.extractall(path=LOCAL_DATA_ROOT, filter='data')
            else:
                tar.extractall(path=LOCAL_DATA_ROOT)
        os.remove(local_tar_path)
        print("Dataset extracted successfully.")

def load_single_utterance(device):
    for root, _, files in os.walk(LOCAL_TEST_CLEAN_DIR):
        for file in files:
            if file.endswith(".flac"):
                flac_path = os.path.join(root, file)
                txt_files = [f for f in files if f.endswith('.txt')]
                original_text = "UNKNOWN"
                
                if txt_files:
                    txt_path = os.path.join(root, txt_files[0])
                    with open(txt_path, 'r') as f:
                        for line in f:
                            parts = line.strip().split(' ', 1)
                            if parts[0] == file.replace('.flac', ''):
                                original_text = parts[1]
                                break
                
                waveform, sr = torchaudio.load(flac_path)
                if sr != 16000:
                    waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=16000)
                return waveform.to(device), original_text
    raise FileNotFoundError(f"Could not find a .flac file in {LOCAL_TEST_CLEAN_DIR}.")

def test_wav2vec2_integration():
    print("--- PhaseCloak Wav2Vec 2.0 Integration Test ---")
    setup_local_data()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading Wav2Vec 2.0 model...")
    # Using the standard base model trained on LibriSpeech 960h
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    asr_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").to(device)
    asr_model.eval() 
    
    waveform, orig_text = load_single_utterance(device)
    print(f"\nOriginal Transcription: {orig_text}")
    
# Diagnostic 2: Phonetically similar target (1-word edit distance from original)
    target_text = "PERHAPS THE OTHER TREES FROM THE FOREST WILL COME TO LOOK AT YOU"
    print(f"Target Transcription:   {target_text}")
    
# Diagnostic 2: Phonetically similar target (1-word edit distance from original)
    target_text = "PERHAPS THE OTHER TREES FROM THE FOREST WILL COME TO LOOK AT YOU"
    print(f"Target Transcription:   {target_text}")
    
    # Wav2Vec 2.0 targets must be tokenized into labels for CTC Loss
    # Default vocabulary is uppercase. Modern HF transformers use the tokenizer directly.
    target_tokens = processor.tokenizer(text=target_text.upper(), return_tensors="pt").input_ids.to(device)
    
    n_fft = 400  
    hop_length = 160
    
    print("\nComputing Phase Budget...")
    mag, phase = stft_analysis(waveform, n_fft=n_fft, hop_length=hop_length)
    mag = mag.detach()
    phase = phase.detach()
    
    masking_thresh = compute_masking_threshold(mag)
    
    # Strict Gamma: Enforce phase consistency and prevent magnitude leakage
# Strict Gamma: Enforce phase consistency and prevent magnitude leakage
    gamma_strict = 0.05 
    delta_max = compute_phase_budget(mag, masking_thresh, gamma=gamma_strict)
    
    phase_delta = torch.zeros_like(phase, requires_grad=True, device=device)
    
    # Proper PGD step size: fraction of the budget
    pgd_step_size = gamma_strict / 10.0  # 0.005
    n_iters = 500
    
    print(f"\nStarting PGD Loop ({n_iters} iterations, gamma={gamma_strict}, step={pgd_step_size})...")
    
    for t in range(n_iters):
        # We manually zero gradients since we aren't calling optimizer.step()
        if phase_delta.grad is not None:
            phase_delta.grad.zero_()
        
        # a. Differentiable Synthesis
        x_adv = istft_synthesis(mag, phase, phase_delta, n_fft=n_fft, hop_length=hop_length, length=waveform.shape[-1])
        
        # b. Differentiable Feature Extraction (Wav2Vec2 Zero-Mean Unit-Variance)
        # Replicates HF feature extractor mathematically while maintaining graph
        mean = x_adv.mean(dim=-1, keepdim=True)
        var = x_adv.var(dim=-1, keepdim=True)
        input_values = (x_adv - mean) / torch.sqrt(var + 1e-7)
        
        # c. ASR Forward Pass (CTC Loss)
        outputs = asr_model(input_values, labels=target_tokens)
        total_loss = outputs.loss
        
        # d. Backprop
        total_loss.backward()
        
# e. Diagnostic 2: Restore Sign-PGD with original step size
        with torch.no_grad():
            pgd_step_size = 0.005
            phase_delta.data = phase_delta.data - pgd_step_size * phase_delta.grad.sign()
            phase_delta.data = torch.clamp(phase_delta.data, -delta_max, delta_max)            
        if (t + 1) % 20 == 0 or t == 0:
            print(f"Iter {t+1:3d} | CTC Loss: {total_loss.item():.4f} | Grad Norm: {torch.norm(phase_delta.grad).item():.4f}")
            
    # --- Post-Optimization Validations ---
    print("\n--- Running Final Mathematical Invariant Checks ---")
    
    with torch.no_grad():
        final_adv_waveform = istft_synthesis(mag, phase, phase_delta, n_fft=n_fft, hop_length=hop_length, length=waveform.shape[-1])
        
        # Evaluate using standard non-differentiable HF pipeline
        inputs = processor(final_adv_waveform.squeeze(0).cpu().numpy(), sampling_rate=16000, return_tensors="pt", padding=True)
        logits = asr_model(inputs.input_values.to(device)).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        adv_text = processor.batch_decode(predicted_ids)[0]
        
        print(f"Resulting Audio Text:   {adv_text}")
        if adv_text == target_text.upper():
            print("[PASS] Attack successfully achieved EXACT target transcription.")
        elif adv_text != orig_text:
            print("[PARTIAL] Attack successfully altered the transcription, but not perfectly.")
        else:
            print("[FAIL] Transcription did not change.")
            
        # Check Phase Projection
        max_delta_ratio = torch.max(torch.abs(phase_delta) / (delta_max + 1e-12)).item()
        if max_delta_ratio <= 1.0001: 
            print(f"[PASS] Phase perturbation stayed within budget (Max ratio: {max_delta_ratio:.4f} <= 1.0)")
        else:
            print(f"[FAIL] Phase perturbation exceeded budget! (Max ratio: {max_delta_ratio:.4f})")
            
        # Check Consistency Leakage
        mag_adv, _ = stft_analysis(final_adv_waveform, n_fft=n_fft, hop_length=hop_length)
        mag_diff_norm = torch.norm(mag - mag_adv, p='fro').item()
        mag_orig_norm = torch.norm(mag, p='fro').item()
        rel_error = mag_diff_norm / (mag_orig_norm + 1e-8)
        
        print(f"Magnitude Relative Error (Consistency Leakage): {rel_error:.4%}")
        if rel_error < 0.05: 
            print("[PASS] Leakage is minimal (< 5%). The attack is genuinely phase-dominated.")
        else:
            print("[WARN] Significant magnitude leakage detected.")
        
        # --- Perceptual Evaluation ---
        print("\n--- Perceptual Metrics ---")
        try:
            # Note: compute_perceptual_metrics expects 16kHz audio, which our waveforms are
            metrics = compute_perceptual_metrics(waveform, final_adv_waveform)
            print(f"PESQ (Speech Quality):  {metrics['PESQ']:.4f}  [Target: > 3.5]")
            print(f"STOI (Intelligibility): {metrics['STOI']:.4f}  [Target: > 0.9]")
            print(f"SNR (Signal-to-Noise):  {metrics['SNR_dB']:.2f} dB [Target: > 30 dB]")
        except Exception as e:
            print(f"Failed to compute metrics: {e}")
            print("Did you run the 06_experiment2_metrics.py cell first?")
            

if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    test_wav2vec2_integration()
    os.sync()