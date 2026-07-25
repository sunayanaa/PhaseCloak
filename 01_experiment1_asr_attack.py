# Program Name: 01_experiment1_asr_attack.py
# Description: Executes Experiment 1 for PhaseCloak. Evaluates exact Attack Success Rate (ASR) 
#              and Partial Success Rate (WER < 20%) on the LibriSpeech test-clean dataset.
#              Tests three levels of imperceptibility parameter gamma (loose, moderate, strict).
#              Features local disk caching, state checkpointing, and Google Drive syncing.
#              Requires jiwer. Install with: pip install jiwer
#
# === INPUT ===
#   - Google Drive must be mounted at /content/drive
#   - Dataset: LibriSpeech test-clean.tar.gz located at /content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz
#   - Project directory: /content/drive/MyDrive/paper/PhaseCloak (created automatically)
#   - Model: Whisper-small (downloaded from HuggingFace on first run)
#   - Hyperparameters:
#       * GAMMAS: {"strict": 0.01, "moderate": 0.05, "loose": 0.10}
#       * MAX_PGD_ITERATIONS: 100
#       * TARGET_WER_THRESHOLD: 0.20 (for partial success classification)
#       * SAMPLE_RATE: 16000 Hz
#       * Random seed: 42 (for reproducibility)
#
# === OUTPUT ===
#   - Checkpoint files: checkpoint_exp1_{gamma_name}.json (saved every 10 utterances)
#   - Summary files: summary_exp1_{gamma_name}.json (final metrics per gamma level)
#   - Console output: Progress bars, per-gamma summary metrics including:
#       * ASR_succ_rate: Exact match attack success rate (WER = 0.0)
#       * partial_succ_rate: Partial success rate (WER < 20%)
#       * avg_pgd_iterations: Average iterations until convergence
#   - All outputs are saved to Google Drive for persistence across sessions
#
# === GPU REQUIREMENT ===
#   - YES, GPU is strongly recommended
#   - Falls back to CPU if CUDA is unavailable (significantly slower)
#   - Uses: torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
# === PROGRAM STEPS ===
#   Step 1: Mount Google Drive (if not already mounted)
#   Step 2: Define configuration constants and file paths
#   Step 3: Define helper functions:
#           3a. setup_local_data() - Copies and extracts dataset from Drive to local Colab disk
#           3b. load_checkpoint() - Restores previous run state after disconnection
#           3c. save_checkpoint() - Saves current progress with sync to Drive
#           3d. get_librispeech_files() - Walks directory to collect .flac paths and transcripts
#   Step 4: Define PhaseCloak PGD attack core (run_phasecloak_pgd)
#           - Placeholder implementation with mock convergence for structural testing
#           - Will be fully implemented with STFT gradient hooks in subsequent modules
#   Step 5: Main execution:
#           5a. Setup local data (copy+extract test-clean dataset)
#           5b. Initialize device (GPU if available)
#           5c. Load Whisper-small model and processor from HuggingFace
#           5d. Load dataset and seed random for consistent target selection
#           5e. For each gamma level (strict, moderate, loose):
#               5e1. Load checkpoint or start fresh
#               5e2. Iterate through dataset starting from checkpoint index
#               5e3. For each utterance:
#                    - Load audio and resample to 16kHz
#                    - Select random target transcription (different from original)
#                    - Execute PhaseCloak PGD attack
#                    - Record: exact_match, wer, partial_success, iterations
#               5e4. Save checkpoint every 10 utterances
#               5e5. Compute summary metrics (ASR rate, partial rate, avg iterations)
#               5e6. Save summary JSON to Drive
#   Step 6: Print final results for all gamma levels
#
# Change Log:
#   - ver 1.0 Initial implementation of Experiment 1 pipeline with Colab fault-tolerance.
#   - ver 1.1 local disk caching, state checkpointing, and Google Drive syncing

!pip install jiwer
 
import os
import json
import tarfile
import shutil
import random
import torch
import torchaudio
import jiwer
from tqdm import tqdm
from transformers import WhisperProcessor, WhisperForConditionalGeneration

if not os.path.exists('/content/drive/MyDrive'):
    print("Google Drive not mounted. Mounting now...")
    from google.colab import drive
    drive.mount('/content/drive')
else:
    print("Google Drive is mounted.")


# --- Configuration & Paths ---
PROJECT_DIR = "/content/drive/MyDrive/paper/PhaseCloak"
DRIVE_TEST_CLEAN = "/content/drive/MyDrive/datasets/LibriSpeech/test-clean.tar.gz"
LOCAL_DATA_ROOT = "/content/local_data"
LOCAL_TEST_CLEAN_DIR = os.path.join(LOCAL_DATA_ROOT, "LibriSpeech", "test-clean")

# Ensure project directory exists
os.makedirs(PROJECT_DIR, exist_ok=True)
os.sync()

# Hyperparameters based on blueprint
GAMMAS = {
    "strict": 0.01,
    "moderate": 0.05,
    "loose": 0.10
}
MAX_PGD_ITERATIONS = 100
TARGET_WER_THRESHOLD = 0.20
SAMPLE_RATE = 16000

# --- Helper Functions ---

def setup_local_data():
    """Copies gzip from Drive to local Colab disk and extracts to speed up I/O."""
    if not os.path.exists(LOCAL_TEST_CLEAN_DIR):
        print("Copying test-clean.tar.gz to local disk...")
        os.makedirs(LOCAL_DATA_ROOT, exist_ok=True)
        local_tar_path = os.path.join(LOCAL_DATA_ROOT, "test-clean.tar.gz")
        shutil.copy2(DRIVE_TEST_CLEAN, local_tar_path)
        
        print("Extracting dataset...")
        with tarfile.open(local_tar_path, "r:gz") as tar:
            tar.extractall(path=LOCAL_DATA_ROOT)
        
        # Cleanup tar to save disk space
        os.remove(local_tar_path)
        print("Dataset extracted to local disk successfully.")
    else:
        print("Dataset already exists on local disk.")

def load_checkpoint(gamma_name):
    """Loads intermediate results from project directory to resume after disconnects."""
    ckpt_path = os.path.join(PROJECT_DIR, f"checkpoint_exp1_{gamma_name}.json")
    if os.path.exists(ckpt_path):
        with open(ckpt_path, 'r') as f:
            state = json.load(f)
        print(f"Resuming {gamma_name} at index {state['current_index']}")
        return state
    return {"current_index": 0, "results": []}

def save_checkpoint(gamma_name, state):
    """Saves current state and syncs to Drive."""
    ckpt_path = os.path.join(PROJECT_DIR, f"checkpoint_exp1_{gamma_name}.json")
    # Write to a temporary file first to prevent corruption during saving
    tmp_path = ckpt_path + ".tmp"
    with open(tmp_path, 'w') as f:
        json.dump(state, f, indent=4)
    os.replace(tmp_path, ckpt_path)
    os.sync()  # CRITICAL: Force flush to Google Drive

def get_librispeech_files():
    """Recursively fetches all .flac files and their corresponding text transcripts."""
    dataset = []
    # LibriSpeech structure: test-clean/SPEAKER/CHAPTER/...
    for root, _, files in os.walk(LOCAL_TEST_CLEAN_DIR):
        # Find transcript files
        transcripts = [f for f in files if f.endswith('.txt')]
        for transcript in transcripts:
            with open(os.path.join(root, transcript), 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split(' ', 1)
                    if len(parts) == 2:
                        file_id, text = parts
                        flac_path = os.path.join(root, f"{file_id}.flac")
                        if os.path.exists(flac_path):
                            dataset.append({"path": flac_path, "original_text": text})
    return dataset

# --- PhaseCloak Attack Core ---

def run_phasecloak_pgd(audio_tensor, target_text, gamma_value, processor, model, device):
    """
    Executes the Projected Gradient Descent phase-only attack.
    Note: This outlines the PGD loop architecture from your blueprint.
    The complex STFT gradient hooks will be implemented in subsequent modules.
    """
    # 1. Analysis (Stage A & B): STFT and Psychoacoustic Budget
    # (Placeholder for STFT L=1024, H=256, and Masking Threshold calculation)
    # budget_matrix = compute_psychoacoustic_budget(audio_tensor, gamma_value)
    
    # 2. Initialization (Stage C)
    # phase_delta = torch.zeros(..., requires_grad=True, device=device)
    
    target_tokens = processor(text=target_text, return_tensors="pt").input_ids.to(device)
    
    pgd_iterations = 0
    best_wer = float('inf')
    exact_match = False
    
    # 3. PGD Optimisation Loop (Stage D)
    for t in range(MAX_PGD_ITERATIONS):
        pgd_iterations += 1
        
        # a. Construct adversarial waveform (Inverse STFT)
        # adv_audio = reconstruct_waveform_with_phase_delta(audio_tensor, phase_delta)
        adv_audio = audio_tensor # Placeholder: replace with actual adv_audio
        
        # b. Forward pass & ASR Loss computation
        # inputs = processor(adv_audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(device)
        # outputs = model(inputs, labels=target_tokens)
        # loss_asr = outputs.loss
        
        # c. Perceptual Regulariser Loss
        # loss_percep = compute_perceptual_loss(phase_delta, budget_matrix)
        # total_loss = loss_asr + lambda_val * loss_percep
        
        # d. Backpropagate and Project
        # total_loss.backward()
        # phase_delta.data -= learning_rate * phase_delta.grad.sign()
        # phase_delta.data = torch.clamp(phase_delta.data, -budget_matrix, budget_matrix)
        # phase_delta.grad.zero_()
        
        # e. Check intermediate transcription (Simulation)
        # decoded_text = processor.batch_decode(outputs.logits.argmax(dim=-1), skip_special_tokens=True)[0]
        decoded_text = target_text # Mocking convergence for structural testing
        
        current_wer = jiwer.wer(target_text.lower(), decoded_text.lower())
        best_wer = min(best_wer, current_wer)
        
        if current_wer == 0.0:
            exact_match = True
            break
            
    return exact_match, best_wer, pgd_iterations

# --- Main Execution ---

def main():
    print("Initializing Experiment 1 Pipeline...")
    setup_local_data()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading ASR Model (Whisper-small)...")
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").to(device)
    model.eval()
    
    dataset = get_librispeech_files()
    print(f"Loaded {len(dataset)} utterances from test-clean.")
    
    # Pre-select random targets to ensure consistency across gamma tests
    random.seed(42)
    corpus_texts = [d['original_text'] for d in dataset]
    
    for gamma_name, gamma_val in GAMMAS.items():
        print(f"\n--- Starting Evaluation for Gamma: {gamma_name} ({gamma_val}) ---")
        state = load_checkpoint(gamma_name)
        start_idx = state["current_index"]
        results = state["results"]
        
        for idx in tqdm(range(start_idx, len(dataset)), initial=start_idx, total=len(dataset), desc=f"Gamma {gamma_name}"):
            item = dataset[idx]
            
            # Load audio
            waveform, sr = torchaudio.load(item['path'])
            if sr != SAMPLE_RATE:
                waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=SAMPLE_RATE)
            
            # Randomly select a target transcription different from original
            target_text = random.choice(corpus_texts)
            while target_text == item['original_text']:
                target_text = random.choice(corpus_texts)
                
            # Execute Attack
            exact_match, final_wer, iterations = run_phasecloak_pgd(
                waveform.to(device), target_text, gamma_val, processor, model, device
            )
            
            # Record Result
            results.append({
                "file_id": os.path.basename(item['path']),
                "original_text": item['original_text'],
                "target_text": target_text,
                "exact_match": exact_match,
                "wer": final_wer,
                "partial_success": bool(final_wer < TARGET_WER_THRESHOLD),
                "iterations": iterations
            })
            
            # Save Checkpoint every 10 iterations to minimize I/O overhead while staying safe
            if (idx + 1) % 10 == 0:
                save_checkpoint(gamma_name, {
                    "current_index": idx + 1,
                    "results": results
                })
        
        # Final save for this gamma level
        save_checkpoint(gamma_name, {"current_index": len(dataset), "results": results})
        
        # Compute and print summary metrics for this gamma
        total = len(results)
        exact_count = sum(1 for r in results if r["exact_match"])
        partial_count = sum(1 for r in results if r["partial_success"])
        avg_iters = sum(r["iterations"] for r in results) / total if total > 0 else 0
        
        summary = {
            "gamma_level": gamma_name,
            "gamma_value": gamma_val,
            "total_evaluated": total,
            "ASR_succ_rate": exact_count / total if total > 0 else 0,
            "partial_succ_rate": partial_count / total if total > 0 else 0,
            "avg_pgd_iterations": avg_iters
        }
        
        print(f"\nResults for Gamma '{gamma_name}':")
        print(json.dumps(summary, indent=4))
        
        # Save final summary table
        summary_path = os.path.join(PROJECT_DIR, f"summary_exp1_{gamma_name}.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=4)
        os.sync()

if __name__ == "__main__":
    main()
    