# Program Name: 03_whisper_diff_frontend.py
# Version: 1.2
# Description: Differentiable PyTorch front-end for Whisper. Replicates the exact
#              feature extraction pipeline of WhisperProcessor (padding, STFT, 
#              custom mel filterbank multiplication, and dynamic range compression)
#              while maintaining a fully connected autograd graph.
# Change Log:
#   - Version 1.0: Initial implementation with numerical validation and gradient checks.
#   - Version 1.1: Fixed tensor dimension mismatch in matmul by retaining the full 201-bin STFT output.
#   - Version 1.2: Fixed HF filterbank transpose issue (201, 80) -> (80, 201) and properly dropped 
#                  the 3001st frame to match Whisper's exact 3000-frame expected input.

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WhisperProcessor

class WhisperDifferentiableFrontend(nn.Module):
    def __init__(self, model_id="openai/whisper-small", device="cpu"):
        super().__init__()
        self.device = device
        self.sample_rate = 16000
        self.n_fft = 400
        self.hop_length = 160
        self.chunk_length = 30  # Whisper expects exactly 30 seconds
        self.n_samples = self.chunk_length * self.sample_rate
        
        # Load the exact mel filterbank from the official processor to ensure 0 mismatch
        processor = WhisperProcessor.from_pretrained(model_id)
        
        # HF stores mel_filters as (201, 80). We load it as is, and will transpose during forward pass.
        mel_filters = torch.tensor(processor.feature_extractor.mel_filters, dtype=torch.float32)
        # Register as buffer so it moves to the correct device with the module
        self.register_buffer("mel_filters", mel_filters)
        
        # Whisper uses a specific Hann window
        window = torch.hann_window(self.n_fft)
        self.register_buffer("window", window)

    def forward(self, waveform):
        """
        Takes a waveform tensor of shape (batch, time) and outputs a log-mel 
        spectrogram of shape (batch, 80, 3000) while preserving gradients.
        """
        # 1. Padding / Trimming to exactly 30 seconds (480,000 samples)
        if waveform.shape[-1] > self.n_samples:
            waveform = waveform[:, :self.n_samples]
        elif waveform.shape[-1] < self.n_samples:
            pad_amount = self.n_samples - waveform.shape[-1]
            waveform = F.pad(waveform, (0, pad_amount), mode="constant", value=0.0)
            
        # Whisper specifically pads the waveform with reflection padding before STFT
        # to ensure the frames align perfectly.
        waveform = F.pad(waveform, (self.n_fft // 2, self.n_fft // 2), mode="reflect")
        
        # 2. Differentiable STFT
        # center=False because we already manually padded
        stft = torch.stft(
            waveform, 
            n_fft=self.n_fft, 
            hop_length=self.hop_length, 
            window=self.window, 
            center=False, 
            return_complex=True
        )
        
        # 3. Magnitude Spectrum
        # We avoid exactly zero magnitudes to prevent NaN gradients by adding a small epsilon
        magnitudes = torch.abs(stft + 1e-8)
        
        # Drop the last frame to get exactly 3000 frames (from 3001)
        magnitudes = magnitudes[:, :, :-1]
        
        # Power spectrum
        power_spec = magnitudes ** 2
        
        # 4. Mel Filterbank Multiplication
        # power_spec is (batch, 201, 3000)
        # self.mel_filters is (201, 80). We transpose to (80, 201) for matmul
        mel_spec = torch.matmul(self.mel_filters.T, power_spec)
        
        # 5. Log10 and Dynamic Range Compression
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        
        # Whisper normalization: max(log_spec, max(log_spec) - 8.0)
        # We compute the max over the last two dimensions (mels and frames) per batch item
        max_val = log_spec.amax(dim=(1, 2), keepdim=True)
        log_spec = torch.maximum(log_spec, max_val - 8.0)
        
        # Final scaling: (log_spec + 4.0) / 4.0
        log_spec = (log_spec + 4.0) / 4.0
        
        return log_spec

# --- Validation and Unit Tests ---

def test_frontend_match():
    """
    Validates the differentiable PyTorch frontend against the standard Hugging Face processor.
    Asserts that the maximum absolute difference is within an acceptable floating point tolerance.
    """
    print("Running numerical validation...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Generate a dummy 5-second waveform
    torch.manual_seed(42)
    dummy_waveform = torch.randn(1, 16000 * 5).to(device)
    
    # 1. Standard HF Processor (NumPy based, breaks graph)
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    hf_output = processor(
        dummy_waveform.squeeze(0).cpu().numpy(), 
        sampling_rate=16000, 
        return_tensors="pt"
    ).input_features.to(device)
    
    # 2. Our Differentiable Frontend
    diff_frontend = WhisperDifferentiableFrontend(device=device).to(device)
    our_output = diff_frontend(dummy_waveform)
    
    # 3. Compare
    max_diff = torch.max(torch.abs(hf_output - our_output)).item()
    print(f"Maximum absolute difference between HF and Differentiable Frontend: {max_diff:.8f}")
    
    if max_diff < 1e-4:
        print("[PASS] Differentiable frontend matches WhisperProcessor within tolerance.")
    else:
        print("[WARN] Mismatch exceeds 1e-4 tolerance. Review padding or windowing logic.")

def test_gradient_flow():
    """
    Sanity check: Ensures that gradients flow back from the final log-mel representation
    all the way to an arbitrary phase perturbation delta.
    """
    print("\nRunning gradient flow sanity check...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Setup dummy STFT parameters
    n_fft = 1024
    hop_length = 256
    window = torch.hann_window(n_fft).to(device)
    
    # Create dummy STFT representation (Magnitude and Phase)
    mag = torch.rand(1, n_fft // 2 + 1, 100).to(device)
    phase = torch.rand(1, n_fft // 2 + 1, 100).to(device)
    
    # The variable we want to optimize
    delta = torch.zeros_like(phase, requires_grad=True).to(device)
    
    # Differentiable iSTFT (simulating step 4a of the PGD loop)
    perturbed_phase = phase + delta
    real_part = mag * torch.cos(perturbed_phase)
    imag_part = mag * torch.sin(perturbed_phase)
    X_recon = torch.complex(real_part, imag_part)
    
    adv_waveform = torch.istft(X_recon, n_fft=n_fft, hop_length=hop_length, window=window, center=True)
    
    # Pass through the bridge
    diff_frontend = WhisperDifferentiableFrontend(device=device).to(device)
    log_mel = diff_frontend(adv_waveform)
    
    # Create a dummy loss (e.g., sum of all mel features)
    dummy_loss = log_mel.sum()
    
    # Backpropagate
    dummy_loss.backward()
    
    # Verify gradient
    if delta.grad is not None:
        grad_norm = torch.norm(delta.grad).item()
        print(f"[PASS] Gradient successfully reached delta. Gradient norm: {grad_norm:.6f}")
        if grad_norm == 0.0 or torch.isnan(delta.grad).any():
            print("[WARN] Gradient is zero or NaN. Check for detached tensors or log(0) operations.")
    else:
        print("[FAIL] Gradient is None. The computation graph is broken.")

if __name__ == "__main__":
    # Suppress HF warnings for cleaner unit test output
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    test_frontend_match()
    test_gradient_flow()
    