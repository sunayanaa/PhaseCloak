# Program Name: 02_phasecloak_core.py
# Version: 1.0
# Description: Core computational modules for the PhaseCloak adversarial attack. 
#              Implements magnitude-preserving STFT/iSTFT, psychoacoustic masking thresholds, 
#              perceptual phase budgeting, and the differentiable PGD optimization loop.
# Change Log:
#   - Version 1.0: Initial implementation of STFT wrappers, basic psychoacoustic model, and PGD loop.

import torch
import torchaudio
import math
import numpy as np

# --- 1. STFT Analysis and Synthesis ---

def stft_analysis(x, n_fft=1024, hop_length=256, window=None):
    """
    Computes STFT and returns detached magnitude and phase.
    """
    if window is None:
        window = torch.hann_window(n_fft).to(x.device)
        
    # STFT requires 2D input (batch, time)
    if x.dim() == 1:
        x = x.unsqueeze(0)
        
    X = torch.stft(x, n_fft=n_fft, hop_length=hop_length, window=window, 
                   return_complex=True, center=True)
    
    magnitude = torch.abs(X)
    phase = torch.angle(X)
    
    return magnitude, phase

def istft_synthesis(magnitude, phase, phase_delta, n_fft=1024, hop_length=256, window=None, length=None):
    """
    Reconstructs waveform. Differentiable with respect to phase_delta.
    Magnitude is strictly preserved.
    """
    if window is None:
        window = torch.hann_window(n_fft).to(magnitude.device)
        
    # Reconstruct complex STFT with perturbed phase
    perturbed_phase = phase + phase_delta
    
    # X = |X| * e^(j * phi)
    real_part = magnitude * torch.cos(perturbed_phase)
    imag_part = magnitude * torch.sin(perturbed_phase)
    X_recon = torch.complex(real_part, imag_part)
    
    x_recon = torch.istft(X_recon, n_fft=n_fft, hop_length=hop_length, 
                          window=window, center=True, length=length)
    
    return x_recon

# --- 2. Psychoacoustic Masking Computation ---

def _absolute_threshold_hearing(f):
    """
    Approximates the Absolute Threshold of Hearing (ATH) in dB SPL.
    Terhardt's approximation.
    """
    f = max(f, 20.0) # Avoid log(0) and low-freq divergence
    f_khz = f / 1000.0
    ath = 3.64 * (f_khz ** -0.8) - 6.5 * math.exp(-0.6 * (f_khz - 3.3)**2) + 0.001 * (f_khz ** 4)
    return ath

def compute_masking_threshold(mag_spectrum, sr=16000, n_fft=1024):
    """
    Computes a simplified simultaneous masking threshold matrix T[m,k].
    Detached from PyTorch autograd graph (computed using standard tensors/numpy logic).
    """
    device = mag_spectrum.device
    mag = mag_spectrum.detach().cpu().numpy()
    batch_size, num_bins, num_frames = mag.shape
    
    # Frequencies for each bin
    freqs = np.linspace(0, sr / 2, num_bins)
    ath_curve = np.array([_absolute_threshold_hearing(f) for f in freqs])
    
    # Power spectrum (simplified SPL approximation)
    power_spec = mag ** 2
    
    # Simplified Masking: Add ATH to a scaled version of the local energy
    # In a full MPEG model, this would involve spreading functions across Bark bands.
    # For Pass 1: We assume strong tonal bins mask their immediate neighbors.
    T = np.zeros_like(power_spec)
    
    for b in range(batch_size):
        for m in range(num_frames):
            frame_power = power_spec[b, :, m]
            # Convert frame power to pseudo-dB, adding a small epsilon
            frame_db = 10 * np.log10(frame_power + 1e-12)
            
            # Simple uniform masking offset (e.g., -10 dB from peak signal)
            masking_db = np.maximum(frame_db - 10.0, ath_curve)
            
            # Convert back to linear power scale
            T[b, :, m] = 10 ** (masking_db / 10.0)
            
    return torch.tensor(T, dtype=torch.float32, device=device)

# --- 3. Phase Sensitivity & Budget ---

def compute_phase_budget(magnitude, masking_threshold, sr=16000, gamma=0.1, alpha=1.0, beta=1.0, tau=200):
    """
    Calculates the allowable phase perturbation budget Δmax[m,k] per time-frequency bin.
    """
    device = magnitude.device
    batch_size, num_bins, num_frames = magnitude.shape
    freqs = torch.linspace(0, sr / 2, num_bins, device=device)
    
    # 1. Signal-to-Mask Ratio
    power_spec = magnitude ** 2
    smr = power_spec / (masking_threshold + 1e-12)
    
    # 2. Spectral Flux (Transient Sensitivity)
    # SF[m] = || |X[m]| - |X[m-1]| ||_2
    sf = torch.zeros((batch_size, num_frames), device=device)
    sf[:, 1:] = torch.norm(magnitude[:, :, 1:] - magnitude[:, :, :-1], dim=1)
    sf = sf.unsqueeze(1) # Broadcastable to (batch, 1, time)
    
    # 3. Low-frequency weighting g(k)
    # Increase sensitivity below k0 ~ 1kHz
    k0 = 1000.0 
#    g_k = 1.0 / (1.0 + torch.exp(-(freqs - k0) / tau))
    g_k = 1.0 / (1.0 + torch.exp((freqs - k0) / tau))
    g_k = g_k.view(1, -1, 1) # Broadcastable to (batch, freq, 1)
    
    # Compute Sigma
    sigma = alpha * smr * (1.0 + beta * sf) * g_k
    
    # Prevent division by zero and extreme values
    sigma = torch.clamp(sigma, min=1e-6)
    
    # Allowable budget Δmax[m,k]
    delta_max = gamma / sigma
    
    # Phase is bounded by [-pi, pi]
    delta_max = torch.clamp(delta_max, max=math.pi)
    
    return delta_max

# --- 4. PGD Optimization Loop ---

def phasecloak_attack(x, asr_model, processor, target_text, gamma=0.1, n_iters=100, lr=0.01, lambda_reg=0.1):
    """
    Wires the components together and runs the PGD loop.
    x: clean audio waveform tensor (1, time)
    """
    device = x.device
    n_fft = 1024
    hop_length = 256
    
    # Target transcription setup
    target_tokens = processor(text=target_text, return_tensors="pt").input_ids.to(device)
    
    # 1. Analysis (Detached)
    mag, phase = stft_analysis(x, n_fft, hop_length)
    mag = mag.detach()
    phase = phase.detach()
    
    # 2. Psychoacoustic Constraints (Detached)
    masking_thresh = compute_masking_threshold(mag)
    delta_max = compute_phase_budget(mag, masking_thresh, gamma=gamma)
    
    # 3. Initialization
    phase_delta = torch.zeros_like(phase, requires_grad=True, device=device)
    optimizer = torch.optim.Adam([phase_delta], lr=lr)
    
    best_loss = float('inf')
    best_delta = phase_delta.clone().detach()
    
    # 4. Optimization Loop
    for t in range(n_iters):
        optimizer.zero_grad()
        
        # a. Differentiable Synthesis
        x_adv = istft_synthesis(mag, phase, phase_delta, n_fft, hop_length, length=x.shape[-1])
        
        # b. Forward pass through ASR
        # Note: Depending on the specific ASR model (Whisper/DeepSpeech), the feature extraction 
        # must also be differentiable. Whisper's processor usually isn't, so we compute log-mel in PyTorch.
        # For simplicity in this architectural outline, we assume 'asr_model' accepts waveforms 
        # or we have a differentiable front-end wrapper.
        
        # Placeholder for differentiable frontend:
        inputs = processor(x_adv.squeeze(0).cpu().detach().numpy(), sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(device)
        
        # Since standard processor breaks grad, we need a custom diff-frontend here in actual run.
        # Assuming input_features maintains gradient for the sake of the architectural pipeline:
        input_features.requires_grad = True 
        
        outputs = asr_model(input_features, labels=target_tokens)
        loss_asr = outputs.loss
        
        # c. Perceptual Regularizer
        loss_percep = torch.sum((torch.abs(phase_delta) / (delta_max + 1e-8)) ** 2)
        
        # Total loss
        total_loss = loss_asr + lambda_reg * loss_percep
        
        # d. Backpropagation
        total_loss.backward()
        
        # e. PGD Projection (Sign method or raw grad)
        with torch.no_grad():
            # Update
            phase_delta.data = phase_delta.data - lr * phase_delta.grad.sign()
            # Project onto [-Δmax, Δmax]
            phase_delta.data = torch.clamp(phase_delta.data, -delta_max, delta_max)
            
            # Save best candidate
            if total_loss.item() < best_loss:
                best_loss = total_loss.item()
                best_delta = phase_delta.clone().detach()
                
    # Final Synthesis with best delta
    final_x_adv = istft_synthesis(mag, phase, best_delta, n_fft, hop_length, length=x.shape[-1])
    
    return final_x_adv.detach(), best_delta
    
    
    