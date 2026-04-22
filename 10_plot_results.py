# Program Name: 10_plot_results.py
# Version: 1.0
# Description: Reads the PhaseCloak batch evaluation CSV and generates 
#              publication-ready plots for Pareto Tradeoff, STOI, and SNR.
# PRE-REQUISITES: pip install pandas matplotlib numpy

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

if not os.path.exists('/content/drive/MyDrive'):
    print("Google Drive not mounted. Mounting now...")
    from google.colab import drive
    drive.mount('/content/drive')
else:
    print("Google Drive is securely mounted.")


# --- Configuration ---
INPUT_CSV = "/content/drive/MyDrive/paper/PhaseCloak/batch_results_wav2vec2.csv"

def generate_plots():
    if not os.path.exists(INPUT_CSV):
        print(f"Error: Could not find {INPUT_CSV}. Ensure it is in the same directory.")
        return

    print(f"Loading data from {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)

    # --- Data Cleaning & Pre-processing ---
    # Convert 'Success' column (Yes/No) to binary 1/0
    df['Success_Num'] = df['Success'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)

    # Ensure all metric columns are purely numeric (handles any accidental string artifacts)
    metrics = ['PESQ', 'STOI', 'SNR_dB', 'Leakage_Pct', 'Gamma']
    for col in metrics:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop any rows where metrics failed to compute
    df = df.dropna(subset=['Gamma', 'PESQ', 'STOI'])

    # --- Aggregation ---
    print("Aggregating metrics by Gamma budget...")
    agg_df = df.groupby('Gamma').agg(
        Success_Rate=('Success_Num', 'mean'),
        PESQ_mean=('PESQ', 'mean'),
        PESQ_std=('PESQ', 'std'),
        STOI_mean=('STOI', 'mean'),
        STOI_std=('STOI', 'std'),
        SNR_mean=('SNR_dB', 'mean'),
        SNR_std=('SNR_dB', 'std'),
        Count=('File_ID', 'count')
    ).reset_index()

    # Convert Success Rate to a percentage (0-100)
    agg_df['Success_Rate_Pct'] = agg_df['Success_Rate'] * 100

    print("\n--- Aggregated Results ---")
    print(agg_df[['Gamma', 'Success_Rate_Pct', 'PESQ_mean', 'STOI_mean', 'SNR_mean', 'Count']])

    # --- Plotting Setup ---
    # Set global styling for IEEE-style academic plots
    plt.style.use('default')
    plt.rcParams.update({'font.size': 12, 'axes.labelsize': 12, 'axes.titlesize': 14})

    # =========================================================
    # PLOT 1: The Pareto Tradeoff Curve (Success vs. PESQ)
    # =========================================================
    print("\nGenerating Pareto Curve...")
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Axis 1 (Left): Attack Success Rate
    color1 = 'tab:red'
    ax1.set_xlabel(r'Phase Budget ($\gamma$)')
    ax1.set_ylabel('Attack Success Rate (%)', color=color1, fontweight='bold')
    line1 = ax1.plot(agg_df['Gamma'], agg_df['Success_Rate_Pct'], marker='o', 
                     color=color1, linewidth=2.5, markersize=8, label='Success Rate')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_ylim(-5, 105)
    ax1.grid(True, alpha=0.3)

    # Axis 2 (Right): PESQ Score
    ax2 = ax1.twinx()  
    color2 = 'tab:blue'
    ax2.set_ylabel('PESQ Score (Speech Quality)', color=color2, fontweight='bold')
    line2 = ax2.plot(agg_df['Gamma'], agg_df['PESQ_mean'], marker='s', 
                     color=color2, linewidth=2.5, markersize=8, linestyle='--', label='PESQ')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim(1.0, 4.5)

    # Combine legends from both axes
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right')

    plt.title('PhaseCloak Pareto Curve: Attack Success vs. Perceptual Quality')
    fig.tight_layout()  
    plt.savefig('/content/drive/MyDrive/paper/PhaseCloak/pareto_curve.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # =========================================================
    # PLOT 2: STOI Intelligibility Floor
    # =========================================================
    print("Generating Intelligibility Curve...")
    plt.figure(figsize=(8, 5))
    
    # Plot the mean line
    plt.plot(agg_df['Gamma'], agg_df['STOI_mean'], marker='^', color='forestgreen', 
             linewidth=2.5, markersize=8, label='Mean STOI')
    
    # Plot the variance (Standard Deviation band)
    plt.fill_between(agg_df['Gamma'], 
                     agg_df['STOI_mean'] - agg_df['STOI_std'], 
                     agg_df['STOI_mean'] + agg_df['STOI_std'], 
                     color='forestgreen', alpha=0.2, label=r'$\pm 1$ Std Dev')
    
    # Add the critical 0.90 threshold line
    plt.axhline(y=0.9, color='darkred', linestyle=':', linewidth=2, 
                label='Intelligibility Threshold (0.90)')
    
    plt.xlabel('Phase Budget ($\gamma$)')
    plt.ylabel('STOI Score')
    plt.title(r'Intelligibility Preservation (STOI vs $\gamma$)')
    plt.ylim(0.85, 1.05)
    plt.legend(loc='lower left')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/paper/PhaseCloak/stoi_curve.png', dpi=300, bbox_inches='tight')
    plt.close()

    # =========================================================
    # PLOT 3: SNR Degradation
    # =========================================================
    print("Generating SNR Degradation Curve...")
    plt.figure(figsize=(8, 5))
    
    plt.plot(agg_df['Gamma'], agg_df['SNR_mean'], marker='d', color='purple', 
             linewidth=2.5, markersize=8, label='Mean SNR')
    
    plt.fill_between(agg_df['Gamma'], 
                     agg_df['SNR_mean'] - agg_df['SNR_std'], 
                     agg_df['SNR_mean'] + agg_df['SNR_std'], 
                     color='purple', alpha=0.2)

    plt.xlabel(r'Phase Budget ($\gamma$)')
    plt.ylabel('Signal-to-Noise Ratio (dB)')
    plt.title(r'Perturbation Energy (SNR vs $\gamma$)')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/paper/PhaseCloak/snr_curve.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("\nSuccess! All 3 plots saved as high-resolution PNGs (pareto_curve.png, stoi_curve.png, snr_curve.png).")
    os.sync()

if __name__ == "__main__":
    generate_plots()