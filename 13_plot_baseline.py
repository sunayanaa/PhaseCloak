# Program Name: 13_plot_baseline.py
# Version: 1.0
# Description: Generates the comparative baseline analysis plot (Success Rate vs PESQ/STOI) 
#              for PhaseCloak vs. Time-Domain PGD.
# PRE-REQUISITES: pip install pandas matplotlib numpy

import pandas as pd
import matplotlib.pyplot as plt
import os

if not os.path.exists('/content/drive/MyDrive'):
    print("Google Drive not mounted. Mounting now...")
    from google.colab import drive
    drive.mount('/content/drive')
else:
    print("Google Drive is securely mounted.")


# --- Full Absolute Paths for Input and Output ---
PROJECT_DIR = "/content/drive/MyDrive/paper/PhaseCloak"
PHASE_CSV = os.path.join(PROJECT_DIR, "batch_results_wav2vec2.csv")
BASELINE_CSV = os.path.join(PROJECT_DIR, "batch_results_baseline_time.csv")
OUTPUT_IMAGE = os.path.join(PROJECT_DIR, "baseline_comparison_real.png")

def clean_and_aggregate(csv_path, groupby_col):
    """Loads CSV, cleans data types, and aggregates by the specified budget column."""
    df = pd.read_csv(csv_path)
    # Convert 'Success' to binary 1/0
    df['Success_Num'] = df['Success'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
    
    # Coerce metric columns to numeric to handle any accidental string artifacts
    for col in ['PESQ', 'STOI', 'SNR_dB']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    df[groupby_col] = pd.to_numeric(df[groupby_col], errors='coerce')
    df = df.dropna(subset=[groupby_col, 'PESQ', 'STOI'])
    
    # Aggregate by budget
    agg = df.groupby(groupby_col).agg(
        Success_Rate=('Success_Num', 'mean'),
        PESQ_mean=('PESQ', 'mean'),
        STOI_mean=('STOI', 'mean')
    ).reset_index()
    
    # Convert to percentage
    agg['Success_Rate_Pct'] = agg['Success_Rate'] * 100
    return agg

def generate_baseline_plot():
    if not os.path.exists(PHASE_CSV) or not os.path.exists(BASELINE_CSV):
        print("Error: Missing CSV files. Please ensure both PhaseCloak and Baseline CSVs exist.")
        return

    print("Loading and aggregating data...")
    agg_phase = clean_and_aggregate(PHASE_CSV, 'Gamma')
    agg_base = clean_and_aggregate(BASELINE_CSV, 'Epsilon')

    # --- Plotting Setup ---
    plt.style.use('default')
    plt.rcParams.update({'font.size': 12, 'axes.labelsize': 12, 'axes.titlesize': 14})
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # =========================================================
    # Plot 1: PESQ vs Success Rate (Left)
    # =========================================================
    ax1.plot(agg_phase['Success_Rate_Pct'], agg_phase['PESQ_mean'], 
             marker='o', color='tab:blue', linewidth=2.5, markersize=8, 
             label='PhaseCloak (Phase-only)')
             
    ax1.plot(agg_base['Success_Rate_Pct'], agg_base['PESQ_mean'], 
             marker='s', color='tab:red', linewidth=2.5, markersize=8, linestyle='--', 
             label='C&W Baseline (Time-domain)')
             
    ax1.set_xlabel('Attack Success Rate (%)', fontweight='bold')
    ax1.set_ylabel('PESQ Score', fontweight='bold')
    ax1.set_title('Perceptual Quality (PESQ) vs. Success Rate')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # =========================================================
    # Plot 2: STOI vs Success Rate (Right)
    # =========================================================
    ax2.plot(agg_phase['Success_Rate_Pct'], agg_phase['STOI_mean'], 
             marker='o', color='tab:green', linewidth=2.5, markersize=8, 
             label='PhaseCloak (Phase-only)')
             
    ax2.plot(agg_base['Success_Rate_Pct'], agg_base['STOI_mean'], 
             marker='s', color='tab:orange', linewidth=2.5, markersize=8, linestyle='--', 
             label='C&W Baseline (Time-domain)')
             
    ax2.axhline(y=0.9, color='darkred', linestyle=':', linewidth=2, 
                label='Intelligibility Threshold (0.90)')
                
    ax2.set_xlabel('Attack Success Rate (%)', fontweight='bold')
    ax2.set_ylabel('STOI Score', fontweight='bold')
    ax2.set_title('Intelligibility (STOI) vs. Success Rate')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # --- Save Figure ---
    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Success! Baseline plot saved to:\n  {OUTPUT_IMAGE}")

if __name__ == "__main__":
    generate_baseline_plot()