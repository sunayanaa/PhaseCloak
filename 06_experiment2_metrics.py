# Program Name: 06_experiment2_metrics.py
# Version: 1.0
# Description: Evaluation suite for PhaseCloak adversarial audio. Computes 
#              objective perceptual metrics (PESQ, STOI, and SNR) to quantify 
#              the imperceptibility of the phase perturbations.
#
# === INPUT ===
#   - Clean waveform: PyTorch tensor of shape (1, time) or (time,)
#   - Adversarial waveform: PyTorch tensor of shape (1, time) or (time,)
#   - Sample rate: 16000 Hz (default, must match audio sampling rate)
#   - Audio duration: Any length (typically 3-10 seconds for LibriSpeech utterances)
#   - Dependencies: pesq and pystoi libraries (installed via pip in script)
#
# === OUTPUT ===
#   - Dictionary containing three perceptual metrics:
#       * PESQ (Perceptual Evaluation of Speech Quality):
#           - Range: -0.5 to 4.5 (higher is better)
#           - Target for imperceptible attack: > 3.5
#           - Wideband mode ('wb') used for 16kHz audio
#       * STOI (Short-Time Objective Intelligibility):
#           - Range: 0.0 to 1.0 (higher is better)
#           - Target for imperceptible attack: > 0.9
#           - Extended mode disabled (standard STOI)
#       * SNR (Signal-to-Noise Ratio):
#           - Range: -inf to +inf dB (higher is better)
#           - Target for imperceptible attack: > 30 dB
#           - Returns inf if perfect reconstruction (zero noise)
#   - Console output (when run as main): Dummy test results with a sine wave + noise
#
# === GPU REQUIREMENT ===
#   - GPU is NOT required for metric computation
#   - All computations run on CPU (numpy operations)
#   - Input tensors are automatically moved to CPU with .cpu() before conversion
#
# === PROGRAM STEPS ===
#   Step 1: Install Required Libraries
#           1a. Install pesq (Perceptual Evaluation of Speech Quality)
#           1b. Install pystoi (Short-Time Objective Intelligibility)
#
#   Step 2: Define compute_snr() Function
#           2a. Convert clean and adversarial waveforms to numpy arrays
#           2b. Compute noise = adv - clean
#           2c. Compute power_clean = sum(clean^2)
#           2d. Compute power_noise = sum(noise^2)
#           2e. If power_noise == 0: return inf (perfect reconstruction)
#           2f. Calculate SNR_db = 10 * log10(power_clean / power_noise)
#           2g. Return SNR in decibels
#
#   Step 3: Define compute_perceptual_metrics() Function
#           3a. Squeeze waveforms and move to CPU, convert to numpy arrays
#           3b. Compute PESQ:
#                - Call pesq(sample_rate, clean, adv, 'wb')
#                - Wrap in try/except to handle errors gracefully
#                - 'wb' indicates wideband mode (50-7000 Hz) for 16kHz audio
#           3c. Compute STOI:
#                - Call stoi(clean, adv, sample_rate, extended=False)
#                - Wrap in try/except to handle errors gracefully
#                - extended=False uses standard STOI (not extended version)
#           3d. Compute SNR:
#                - Call compute_snr(clean_waveform, adv_waveform)
#           3e. Return dictionary with all three metrics
#
#   Step 4: Main Execution (when script run directly)
#           4a. Print header: "--- PhaseCloak Perceptual Metrics Test ---"
#           4b. Create dummy 3-second sine wave at 440 Hz (sampling rate 16kHz)
#           4c. Add small Gaussian noise (std=0.01) to simulate adversarial perturbation
#           4d. Call compute_perceptual_metrics() on dummy audio
#           4e. Print results for each metric (formatted to 4 decimal places)
#           4f. Display note on how to use with actual integration script
#
# === USAGE EXAMPLE ===
#   # In  integration script (e.g., 05_wav2vec2_integration.py):
#   from 06_experiment2_metrics import compute_perceptual_metrics
#   
#   # After generating adversarial waveform:
#   metrics = compute_perceptual_metrics(waveform, final_adv_waveform)
#   print(f"PESQ: {metrics['PESQ']:.4f}")
#   print(f"STOI: {metrics['STOI']:.4f}")
#   print(f"SNR:  {metrics['SNR_dB']:.2f} dB")
#
# === KEY DESIGN NOTES ===
#   - PESQ wideband mode ('wb') is used for 16kHz audio (supports 50-7000 Hz range)
#   - STOI extended=False uses the standard intelligibility metric
#   - All metrics use numpy arrays (converted from PyTorch tensors automatically)
#   - Graceful error handling prevents script crashes if metric libraries fail
#   - SNR computed manually (no external dependency) for consistency
#   - Computations are device-agnostic (all operations on CPU after .cpu() call)
#   - Returns inf for SNR when audio is perfectly reconstructed (no noise)
#   - Target thresholds: PESQ > 3.5, STOI > 0.9, SNR > 30 dB for imperceptibility
#
# PRE-REQUISITES: Run !pip install pesq pystoi before executing.
#
# Change Log:
#   - Version 1.0: Initial implementation of PESQ (wideband), STOI, and SNR metrics.

!pip install pesq pystoi
import torch
import numpy as np
from pesq import pesq
from pystoi import stoi

def compute_snr(clean_waveform, adv_waveform):
    """
    Computes the Signal-to-Noise Ratio (SNR) in dB.
    SNR = 10 * log10( Power(clean) / Power(noise) )
    where noise = adv_waveform - clean_waveform
    """
    clean_np = clean_waveform.squeeze().cpu().numpy()
    adv_np = adv_waveform.squeeze().cpu().numpy()
    
    noise = adv_np - clean_np
    
    power_clean = np.sum(clean_np ** 2)
    power_noise = np.sum(noise ** 2)
    
    if power_noise == 0:
        return float('inf') # Perfect reconstruction
        
    snr_db = 10 * np.log10(power_clean / power_noise)
    return snr_db

def compute_perceptual_metrics(clean_waveform, adv_waveform, sample_rate=16000):
    """
    Computes PESQ, STOI, and SNR for a given adversarial example.
    Assumes waveforms are PyTorch tensors of shape (1, time) or (time,).
    """
    # Convert tensors to 1D numpy arrays for the metric libraries
    clean_audio = clean_waveform.squeeze().cpu().numpy()
    adv_audio = adv_waveform.squeeze().cpu().numpy()
    
    # 1. PESQ (Perceptual Evaluation of Speech Quality)
    # Uses 'wb' (wideband) for 16kHz audio. Returns score from -0.5 to 4.5
    try:
        pesq_score = pesq(sample_rate, clean_audio, adv_audio, 'wb')
    except Exception as e:
        print(f"PESQ computation failed: {e}")
        pesq_score = None
        
    # 2. STOI (Short-Time Objective Intelligibility)
    # Returns score from 0.0 to 1.0
    try:
        stoi_score = stoi(clean_audio, adv_audio, sample_rate, extended=False)
    except Exception as e:
        print(f"STOI computation failed: {e}")
        stoi_score = None
        
    # 3. SNR (Signal-to-Noise Ratio)
    snr_score = compute_snr(clean_waveform, adv_waveform)
    
    return {
        "PESQ": pesq_score,
        "STOI": stoi_score,
        "SNR_dB": snr_score
    }

# --- Quick Sanity Test ---
if __name__ == "__main__":
    print("--- PhaseCloak Perceptual Metrics Test ---")
    
    # Create a dummy 3-second 16kHz sine wave
    sr = 16000
    t = torch.linspace(0, 3, sr * 3)
    clean_dummy = torch.sin(2 * torch.pi * 440 * t).unsqueeze(0)
    
    # Add a tiny amount of noise to simulate an adversarial perturbation
    noise = torch.randn_like(clean_dummy) * 0.01
    adv_dummy = clean_dummy + noise
    
    print("Computing metrics on dummy audio...")
    metrics = compute_perceptual_metrics(clean_dummy, adv_dummy, sample_rate=sr)
    
    print("\nResults:")
    for metric, value in metrics.items():
        if value is not None:
            print(f"  {metric}: {value:.4f}")
        else:
            print(f"  {metric}: FAILED")
            
    print("\n[NOTE]: To evaluate your actual attack, pass the `waveform` (clean) and")
    print("`final_adv_waveform` from the integration script into `compute_perceptual_metrics`.")