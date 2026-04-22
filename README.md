# PhaseCloak: Phase-Domain Adversarial Attacks on ASR

PhaseCloak is a framework for generating targeted, intelligibility-preserving adversarial audio attacks by injecting imperceptible perturbations exclusively into the phase domain. This repository contains the core computational modules, integration tests, batch evaluation harnesses, and plotting scripts used to evaluate the attack against Automatic Speech Recognition (ASR) systems like Whisper and Wav2Vec 2.0.

##  Prerequisites & Hardware

**Hardware Requirements:**
* A **GPU** is heavily recommended (and practically required) for batch experiments and PGD optimizations (programs `07`, `08`, `09`, `12`).

**Python Dependencies:**
```bash
pip install torch torchaudio transformers jiwer pesq pystoi pandas matplotlib numpy
```

---
## Data & Reproducibility (`data/` folder)
To ensure exact mathematical reproducibility of the claims in the paper, all raw experimental outputs and the target dataset slice are provided in the `data/` directory.

* **`100-utterances_list.csv`**
  * **Description:** The exact list of 100 LibriSpeech `test-clean` File IDs and their original texts used across all experiments. Using this list ensures complete alignment with the paper's dataset.
* **`batch_results_wav2vec2.csv`**
  * **Paper Mapping:** Experiment 1 (Pareto Sweep) $\rightarrow$ **Section V-A** and **Table I**.
  * **Description:** The core dataset establishing PhaseCloak's efficacy. Contains metrics (PESQ, STOI, SNR, Leakage) across the 5-step phase budget ($\gamma$) sweep.
* **`batch_results_baseline_time.csv`**
  * **Paper Mapping:** Experiment 2 (Time-Domain Baseline) $\rightarrow$ **Section V-B** and **Figure 1** (or corresponding baseline figure).
  * **Description:** Results of the standard $L_\infty$ time-domain PGD attack, demonstrating the catastrophic STOI and PESQ collapse at higher budgets ($\epsilon$).
* **`batch_results_ablation_mid.csv`**
  * **Paper Mapping:** Experiment 3 (CTC Ablation) $\rightarrow$ **Section V-C** and **Figure 2** (or corresponding ablation figure).
  * **Description:** Results from forcing the targeted edits to the middle of the sentence, proving PhaseCloak's robustness against the CTC "ripple effect".

---


## Repository Structure

### 1. Core Computational Framework
These scripts contain the fundamental math and model architectures required for the PhaseCloak attack.

* **`02_phasecloak_core.py` (v1.0)**
  * **Description:** The core mathematical engine of PhaseCloak. Implements magnitude-preserving STFT/iSTFT wrappers, psychoacoustic masking thresholds, perceptual phase budgeting, and the differentiable Projected Gradient Descent (PGD) optimization loop.
  * *Note: This must be run/imported before almost all other scripts in the repository.*

* **`03_whisper_diff_frontend.py` (v1.2)**
  * **Description:** A custom differentiable PyTorch front-end for OpenAI's Whisper. Replicates the exact feature extraction pipeline of `WhisperProcessor` (padding, STFT, custom mel filterbank multiplication, and dynamic range compression) while maintaining a fully connected autograd graph for backward passes.

### 2. Single-Utterance Prototyping
Used for testing and verifying the mathematical integrity of the attack on isolated audio files.

* **`04_single_utterance_integration.py` (v1.5)**
  * **Description:** Integration test targeting **Whisper**. Wires the STFT core, psychoacoustic budgeting, and the differentiable Whisper frontend into a functional PGD loop. Features rigorous checks for magnitude preservation and budget invariants.
  * **Prerequisites:** Run `02_phasecloak_core.py` and `03_whisper_diff_frontend.py` first.

* **`05_wav2vec2_integration.py` (v1.0)**
  * **Description:** Integration test targeting **Wav2Vec 2.0**. Demonstrates that phase-dependent models (which take raw waveform inputs) can be successfully attacked with extremely tight phase ($\gamma$) budgets and minimal magnitude consistency leakage via CTC loss.
  * **Prerequisites:** Run `02_phasecloak_core.py` first.

### 3. Batch Experiments & Evaluation
Harnesses for running large-scale evaluations over the LibriSpeech `test-clean` dataset.

* **`01_experiment1_asr_attack.py` (v1.1)**
  * **Description:** Executes Experiment 1. Evaluates exact Attack Success Rate (ASR) and Partial Success Rate (WER < 20%) using three levels of imperceptibility parameter $\gamma$ (loose, moderate, strict). Includes local disk caching and Google Drive syncing.
  
* **`06_experiment2_metrics.py` (v1.0)**
  * **Description:** Evaluation suite for PhaseCloak adversarial audio. Computes objective perceptual metrics (PESQ wideband, STOI, and SNR) to quantify the imperceptibility of the phase perturbations.

* **`07_gamma_sweep.py` (v1.0)**
  * **Description:** The underlying sweep logic for generating the PhaseCloak Pareto curve. Iterates over specific $\gamma$ thresholds on isolated files, recording PESQ, STOI, SNR, magnitude leakage, and success rates.
  * **Prerequisites:** GPU required. Run `01_experiment1_asr_attack.py` and `02_phasecloak_core.py` first.

* **`08_batch_evaluation.py` (v3.0)**
  * **Description:** The primary batch evaluation harness. Evaluates $N$ utterances from LibriSpeech across a $\gamma$ sweep. Automatically generates minimal-edit-distance targets (end-of-sentence edits). Features robust Colab fault-tolerance, state resumption, aggressive FUSE flushing, and stdout backups.
  * **Prerequisites:** GPU required. Run `02_phasecloak_core.py` first.

* **`09_ablation_middle_edit.py` (v1.1)**
  * **Description:** Ablation study script designed to test the CTC alignment "ripple effect". Forces the targeted edit to occur *early/in the middle* of the sentence to observe the necessary increase in $\gamma$ thresholds compared to end-of-sentence edits.
  * **Prerequisites:** GPU required. Run `02_phasecloak_core.py` first.

* **`12_baseline_time_pgd.py`**
  * **Description:** A standard time-domain PGD baseline attack for comparison against PhaseCloak. Instead of sweeping the phase budget $\gamma$, it sweeps the time-domain amplitude budget $\epsilon$ across `{0.001, 0.002, 0.005, 0.010, 0.020}`. Uses the exact same model, edits, and evaluation metrics.
  * **Prerequisites:** GPU required. Run `01_experiment1_asr_attack.py` first.

### 4. Visualization & Plotting
Scripts for converting generated CSV data into publication-ready graphs.

* **`10_plot_results.py` (v1.0)**
  * **Description:** Reads the PhaseCloak batch evaluation CSV and generates publication-ready plots for the Pareto Tradeoff, STOI thresholds, and SNR distributions.

* **`11_plot_ablation.py` (v1.0)**
  * **Description:** Generates the comparative ablation analysis plot, contrasting the Success Rate and PESQ metrics of end-of-sentence edits against middle-of-sentence edits.

---

##  Recommended Execution Pipeline

To reproduce the core findings of the PhaseCloak paper, follow this execution order:

1. **Load Core:** `02_phasecloak_core.py`
2. **Run Main Experiment:** `08_batch_evaluation.py`
3. **Run Baseline Comparison:** `12_baseline_time_pgd.py`
4. **Run CTC Ablation:** `09_ablation_middle_edit.py`
5. **Generate Plots:** `10_plot_results.py` and `11_plot_ablation.py`

