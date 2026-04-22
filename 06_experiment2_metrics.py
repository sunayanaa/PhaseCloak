# Program Name: 06_experiment2_metrics.py
# Version: 1.0
# Description: Evaluation suite for PhaseCloak adversarial audio. Computes 
#              objective perceptual metrics (PESQ, STOI, and SNR) to quantify 
#              the imperceptibility of the phase perturbations.
# PRE-REQUISITES: Run !pip install pesq pystoi before executing.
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