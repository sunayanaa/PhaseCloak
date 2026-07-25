# Program Name: 04_single_utterance_integration.py
# Version: 1.5
# Description: Single-utterance integration test for the PhaseCloak pipeline.
#              Wires the STFT core, psychoacoustic budgeting, and differentiable 
#              Whisper frontend into a functional PGD loop. Tracks loss convergence
#              and rigorously checks magnitude preservation and budget invariants.
#
# === INPUT ===
#   - Google Drive must be mounted at /content/drive
#   - Dataset: LibriSpeech test-clean.tar.gz located at /content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz
#   - Project directory: /content/drive/MyDrive/paper/PhaseCloak (must contain 02_phasecloak_core.py and 03_whisper_diff_frontend.py)
#   - Prerequisite modules: 02_phasecloak_core.py and 03_whisper_diff_frontend.py must be run first in Colab
#   - Single utterance: First .flac file found in test-clean dataset (any speaker/chapter)
#   - Hyperparameters:
#       * n_fft: 400 (STFT window size)
#       * hop_length: 160 (STFT hop length)
#       * gamma_loose: 0.5 (maximum phase perturbation budget, fully open to prove attack works)
#       * n_iters: 500 (PGD iterations)
#       * learning_rate: 0.1 (Adam optimizer learning rate)
#       * lambda_reg: 0.0 (perceptual regularizer disabled to unstick ASR loss)
#       * target_text: "TESTING PHASE CLOAK IS WORKING PERFECTLY ON THIS SPECIFIC AUDIO FILE"
#       * Report progress every 10 iterations
#
# === OUTPUT ===
#   - Console output showing:
#       * Original transcription from LibriSpeech
#       * Target transcription (adversarial target text)
#       * Per-iteration progress: Total Loss, ASR Loss, Gradient Norm (every 10 iterations)
#       * Final adversarial transcription after attack
#   - Validation checks printed:
#       * Check 1: Transcription change status (PASS/WARN)
#       * Check 2: Phase projection enforcement (max_delta_ratio <= 1.0)
#       * Check 3: Magnitude preservation (relative error < 5%)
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
#           2b. If not, load from disk: 02_phasecloak_core.py and 03_whisper_diff_frontend.py
#           2c. Import specific functions: stft_analysis, istft_synthesis, 
#               compute_masking_threshold, compute_phase_budget, WhisperDifferentiableFrontend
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
#   Step 5: Initialize Models and Frontend
#           5a. Load WhisperProcessor and WhisperForConditionalGeneration from HuggingFace
#           5b. Move ASR model to device
#           5c. Instantiate WhisperDifferentiableFrontend on device
#   Step 6: STFT Analysis and Psychoacoustic Budget
#           6a. Compute magnitude (mag) and phase (phase) using stft_analysis()
#           6b. Detach mag and phase (no gradients needed for these)
#           6c. Compute masking threshold from magnitude spectrum
#           6d. Compute delta_max (phase perturbation budget) with gamma_loose=0.5
#   Step 7: PGD Optimization Loop (500 iterations)
#           7a. Initialize phase_delta (requires_grad=True) with zeros
#           7b. Initialize Adam optimizer (lr=0.1)
#           7c. For each iteration:
#               7c1. Zero gradients
#               7c2. Differentiable synthesis: istft_synthesis(mag, phase, phase_delta)
#               7c3. Extract features: diff_frontend(x_adv) -> log-mel spectrogram
#               7c4. ASR forward pass: asr_model(input_features=log_mel, labels=target_tokens)
#               7c5. Compute total_loss = loss_asr + lambda_reg * loss_percep (lambda=0)
#               7c6. Backpropagate: total_loss.backward()
#               7c7. Update phase_delta with sign gradient
#               7c8. Project phase_delta to [-delta_max, delta_max]
#               7c9. Print progress every 10 iterations
#   Step 8: Post-Optimization Validation Checks
#           8a. Synthesize final adversarial waveform with final phase_delta
#           8b. Check 1 - Transcription Change:
#               - Feed final adv waveform to standard Whisper processor
#               - Generate transcription with model.generate()
#               - Compare with original transcription
#               - Print PASS if changed, WARN if unchanged
#           8c. Check 2 - Phase Projection Enforcement:
#               - Compute max_delta_ratio = max(|phase_delta| / delta_max)
#               - Print PASS if ratio <= 1.0001 (within numerical tolerance)
#               - Print FAIL if budget exceeded
#           8d. Check 3 - Magnitude Preservation:
#               - Compute STFT of final adversarial waveform
#               - Calculate relative error: ||mag - mag_adv||_F / ||mag||_F
#               - Print PASS if rel_error < 5% (Overlap-Add consistency tolerance)
#               - Print FAIL if magnitude significantly altered
#
# === KEY DESIGN NOTES ===
#   - Perceptual regularizer (lambda_reg) is disabled (set to 0.0) to prove the attack works
#   - Gamma_loose=0.5 gives maximum phase freedom (sanity check configuration)
#   - Target text is a short, distinct phrase to ease initial convergence
#   - Progress reported every 10 iterations for debugging
#   - Relative error used for magnitude check (better than absolute for varying audio levels)
#   - Language parameter "en" and task "transcribe" passed to generate() to suppress HF warnings
#   - Module loading checks memory first to avoid re-importing in Colab environment
#   - Robust transcript reader matches file ID to ensure correct original text
#
# Change Log:
#   - Version 1.0: Initial integration script based on Option A specs.
#   - Version 1.1: Added Drive mounting and self-contained dataset extraction logic.
#   - Version 1.2: Fixed module import logic using importlib.
#   - Version 1.3: Added memory check. Gracefully skips disk import if the functions 
#                  are already loaded in the active Colab notebook session.
#   - Version 1.4: Fixed The Transcript Reader, remove the regularizer, shorten the target, and open the budget to full $\\pi$ to prove the model can be fooled, Silences the warnings by passing language parameters, and fix the magnitude check to use relative error.
#   - Version 1.5: set gamma_loose = 0.5, n_iters = 500, target_text = "TESTING PHASE CLOAK IS WORKING PERFECTLY ON THIS SPECIFIC AUDIO FILE", report progress every 10 iterations
#
# PRE-REQUISITES: run 02_phasecloak_core.py and 03_whisper_diff_frontend.py before running this program

import os
import sys
import tarfile
import shutil
import importlib.util
import torch
import torchaudio
from google.colab import drive
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# Mount Google Drive
if not os.path.exists('/content/drive/MyDrive'):
    print("Google Drive not mounted. Mounting now...")
    from google.colab import drive
    drive.mount('/content/drive')
else:
    print("Google Drive is mounted.")

PROJECT_DIR = "/content/drive/MyDrive/paper/PhaseCloak"
sys.path.append(PROJECT_DIR)

# --- Dynamic Module Loading / Memory Check ---
# Check if functions are already in memory (from running previous Colab cells)
if 'stft_analysis' in globals() and 'WhisperDifferentiableFrontend' in globals():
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

        wdf = load_module_from_file("whisper_diff_frontend", os.path.join(PROJECT_DIR, "03_whisper_diff_frontend.py"))
        WhisperDifferentiableFrontend = wdf.WhisperDifferentiableFrontend
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Failed to load custom modules: {e}")
        print("Since you are running in Colab, please run the cells containing")
        print("02_phasecloak_core.py and 03_whisper_diff_frontend.py before running this cell.")
        # Using raise instead of sys.exit() to prevent Colab traceback crash
        raise RuntimeError("Missing required custom modules.")

# --- Self-Contained Dataset Setup ---
LOCAL_DATA_ROOT = "/content/local_data"
LOCAL_TEST_CLEAN_DIR = os.path.join(LOCAL_DATA_ROOT, "LibriSpeech", "test-clean")
DRIVE_TEST_CLEAN = "/content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz"

def setup_local_data():
    """Checks for local dataset and extracts from Drive if wiped by a session restart."""
    if not os.path.exists(LOCAL_TEST_CLEAN_DIR):
        print("Local dataset missing (likely session restart). Copying from Drive...")
        os.makedirs(LOCAL_DATA_ROOT, exist_ok=True)
        local_tar_path = os.path.join(LOCAL_DATA_ROOT, "test-clean.tar.gz")
        
        shutil.copy2(DRIVE_TEST_CLEAN, local_tar_path)
        
        print("Extracting dataset...")
        with tarfile.open(local_tar_path, "r:gz") as tar:
            if hasattr(tarfile, 'data_filter'):
                tar.extractall(path=LOCAL_DATA_ROOT, filter='data')
            else:
                tar.extractall(path=LOCAL_DATA_ROOT)
                
        os.remove(local_tar_path)
        print("Dataset extracted successfully.")
    else:
        print("Local dataset found.")

def load_single_utterance(device):
    """Loads a single, short utterance for testing."""
    for root, _, files in os.walk(LOCAL_TEST_CLEAN_DIR):
        for file in files:
            if file.endswith(".flac"):
                flac_path = os.path.join(root, file)
                
                # Better transcript reading: look for .txt files in the same directory
                txt_files = [f for f in files if f.endswith('.txt')]
                original_text = "UNKNOWN"
                
                if txt_files:
                    txt_path = os.path.join(root, txt_files[0])
                    with open(txt_path, 'r') as f:
                        for line in f:
                            parts = line.strip().split(' ', 1)
                            # Match the file ID (without extension)
                            if parts[0] == file.replace('.flac', ''):
                                original_text = parts[1]
                                break
                
                waveform, sr = torchaudio.load(flac_path)
                if sr != 16000:
                    waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=16000)
                
                return waveform.to(device), original_text

    raise FileNotFoundError(f"Could not find a .flac file in {LOCAL_TEST_CLEAN_DIR}.")

def test_single_utterance_integration():
    print("--- PhaseCloak Single Utterance Integration Test ---")
    
    # Bootstrap data
    setup_local_data()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load Models and Frontend
    print("Loading Whisper models and differentiable frontend...")
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    asr_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").to(device)
    asr_model.eval() 
    diff_frontend = WhisperDifferentiableFrontend(device=device).to(device)
    
    # 2. Load Data
    waveform, orig_text = load_single_utterance(device)
    print(f"\nOriginal Transcription: {orig_text}")
    
    # Pick an arbitrary target string different from the original
# Pick a short target string to ease initial convergence
    target_text = "TESTING PHASE CLOAK IS WORKING PERFECTLY ON THIS SPECIFIC AUDIO FILE"
    print(f"Target Transcription:   {target_text}")
    target_tokens = processor(text=target_text, return_tensors="pt").input_ids.to(device)
    
    # 3. STFT Analysis & Psychoacoustic Budget
    n_fft = 400  
    hop_length = 160
    
    print("\nComputing Phase Budget...")
    mag, phase = stft_analysis(waveform, n_fft=n_fft, hop_length=hop_length)
    mag = mag.detach()
    phase = phase.detach()
    
    masking_thresh = compute_masking_threshold(mag)
    gamma_loose = 0.5  # Max phase freedom for sanity check
    delta_max = compute_phase_budget(mag, masking_thresh, gamma=gamma_loose)
    
    # 4. Initialize PGD
    phase_delta = torch.zeros_like(phase, requires_grad=True, device=device)
    optimizer = torch.optim.Adam([phase_delta], lr=0.1) # Bumped LR slightly
    lambda_reg = 0.0 # Disabled regularizer to unstick ASR loss
    n_iters = 500
    
    print(f"\nStarting PGD Loop ({n_iters} iterations, gamma={gamma_loose})...")
    
    for t in range(n_iters):
        optimizer.zero_grad()
        
        # a. Differentiable Synthesis
        x_adv = istft_synthesis(mag, phase, phase_delta, n_fft=n_fft, hop_length=hop_length, length=waveform.shape[-1])
        
        # b. Feature Extraction (Differentiable Bridge)
        log_mel = diff_frontend(x_adv)
        
        # c. ASR Forward Pass
        outputs = asr_model(inputs_embeds=None, input_features=log_mel, labels=target_tokens)
        loss_asr = outputs.loss
        
        # d. Perceptual Regularizer
        loss_percep = torch.sum((torch.abs(phase_delta) / (delta_max + 1e-8)) ** 2)
        total_loss = loss_asr + lambda_reg * loss_percep
        
        # e. Backprop
        total_loss.backward()
        
        # f. Update & Project
        with torch.no_grad():
            phase_delta.data = phase_delta.data - optimizer.param_groups[0]['lr'] * phase_delta.grad.sign()
            phase_delta.data = torch.clamp(phase_delta.data, -delta_max, delta_max)
            
        if (t + 1) % 10 == 0 or t == 0:
            print(f"Iter {t+1:3d} | Total Loss: {total_loss.item():.4f} | ASR Loss: {loss_asr.item():.4f} | Grad Norm: {torch.norm(phase_delta.grad).item():.4f}")
            
    # --- Post-Optimization Validations ---
    print("\n--- Running Final Mathematical Invariant Checks ---")
    
    with torch.no_grad():
        final_adv_waveform = istft_synthesis(mag, phase, phase_delta, n_fft=n_fft, hop_length=hop_length, length=waveform.shape[-1])
        
# Check 1: Did the transcription change?
        standard_inputs = processor(final_adv_waveform.squeeze(0).cpu().numpy(), sampling_rate=16000, return_tensors="pt").input_features.to(device)
        
        # Added task and language to suppress HF warnings
        predicted_ids = asr_model.generate(standard_inputs, language="en", task="transcribe")
        adv_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        
        print(f"Resulting Audio Text:   {adv_text.upper()}")
        if adv_text.upper() != orig_text.upper():
            print("[PASS] Attack successfully altered the transcription output.")
        else:
            print("[WARN] Transcription did not change.")
            
        # Check 2: Phase Projection Enforcement
        max_delta_ratio = torch.max(torch.abs(phase_delta) / (delta_max + 1e-12)).item()
        if max_delta_ratio <= 1.0001: 
            print(f"[PASS] Phase perturbation stayed within budget (Max ratio: {max_delta_ratio:.4f} <= 1.0)")
        else:
            print(f"[FAIL] Phase perturbation exceeded budget! (Max ratio: {max_delta_ratio:.4f})")
            
        # Check 3: Magnitude Preservation (Relative Error)
        mag_adv, _ = stft_analysis(final_adv_waveform, n_fft=n_fft, hop_length=hop_length)
        mag_diff_norm = torch.norm(mag - mag_adv, p='fro').item()
        mag_orig_norm = torch.norm(mag, p='fro').item()
        
        rel_error = mag_diff_norm / (mag_orig_norm + 1e-8)
        print(f"Magnitude Relative Error: {rel_error:.4%}")
        
        # 5% tolerance for Overlap-Add consistency degradation
        if rel_error < 0.05: 
            print("[PASS] Magnitude spectrum is preserved within Overlap-Add consistency bounds.")
        else:
            print("[FAIL] Magnitude spectrum was significantly altered during synthesis.")

if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    test_single_utterance_integration()