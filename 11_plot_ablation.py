# Program Name: 11_plot_ablation.py
# Version: 1.0
# Description: Generates the comparative ablation analysis plot (Success Rate 
#              and PESQ) for end-of-sentence vs. middle-of-sentence edits.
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
ORIGINAL_CSV = os.path.join(PROJECT_DIR, "batch_results_wav2vec2.csv")
ABLATION_CSV = os.path.join(PROJECT_DIR, "batch_results_ablation_mid.csv")
OUTPUT_IMAGE = os.path.join(PROJECT_DIR, "ablation_analysis.png")

def process_df(df):
    """Cleans and aggregates the raw CSV data by Gamma budget."""
    # Convert 'Success' to binary 1/0
    df['Success_Num'] = df['Success'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
    
    # Coerce metric columns to numeric
    for col in ['PESQ', 'STOI', 'SNR_dB', 'Leakage_Pct']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['Gamma'] = pd.to_numeric(df['Gamma'], errors='coerce')
    
    # Drop rows with missing critical data
    df = df.dropna(subset=['Gamma', 'PESQ', 'STOI'])
    
    # Aggregate metrics
    agg = df.groupby('Gamma').agg(
        Success_Rate=('Success_Num', 'mean'),
        PESQ_mean=('PESQ', 'mean')
    ).reset_index()
    
    # Convert to percentage
    agg['Success_Rate_Pct'] = agg['Success_Rate'] * 100
    return agg

def generate_ablation_plot():
    # Check if files exist
    if not os.path.exists(ORIGINAL_CSV):
        print(f"Error: Original CSV not found at {ORIGINAL_CSV}")
        return
    if not os.path.exists(ABLATION_CSV):
        print(f"Error: Ablation CSV not found at {ABLATION_CSV}")
        return

    print("Loading data...")
    df_orig = pd.read_csv(ORIGINAL_CSV)
    df_abl = pd.read_csv(ABLATION_CSV)

    print("Processing and aggregating data...")
    agg_orig = process_df(df_orig)
    agg_abl = process_df(df_abl)

    # --- Plotting Setup ---
    plt.style.use('default')
    plt.rcParams.update({'font.size': 12, 'axes.labelsize': 12, 'axes.titlesize': 14})
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # =========================================================
    # Plot 1: Success Rate Comparison (Left)
    # =========================================================
    ax1.plot(agg_orig['Gamma'], agg_orig['Success_Rate_Pct'], 
             marker='o', color='tab:red', linewidth=2.5, markersize=8, 
             label='End-of-Sentence Edit')
             
    ax1.plot(agg_abl['Gamma'], agg_abl['Success_Rate_Pct'], 
             marker='^', color='tab:orange', linewidth=2.5, markersize=8, linestyle='--', 
             label='Middle-of-Sentence Edit')
             
    ax1.set_xlabel(r'Phase Budget ($\gamma$)')
    ax1.set_ylabel('Attack Success Rate (%)', fontweight='bold')
    ax1.set_title('Success Rate Plateau (CTC Ripple Effect)')
    ax1.set_ylim(-5, 105)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='lower right')

    # =========================================================
    # Plot 2: PESQ Comparison (Right)
    # =========================================================
    ax2.plot(agg_orig['Gamma'], agg_orig['PESQ_mean'], 
             marker='s', color='tab:blue', linewidth=2.5, markersize=8, 
             label='End-of-Sentence Edit')
             
    ax2.plot(agg_abl['Gamma'], agg_abl['PESQ_mean'], 
             marker='d', color='tab:cyan', linewidth=2.5, markersize=8, linestyle='--', 
             label='Middle-of-Sentence Edit')
             
    ax2.set_xlabel(r'Phase Budget ($\gamma$)')
    ax2.set_ylabel('PESQ Score', fontweight='bold')
    ax2.set_title('Perceptual Quality Degradation')
    ax2.set_ylim(1.0, 4.5)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right')

    # --- Save Figure ---
    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches='tight')
    plt.close()
    os.sync()
    
    print(f"Success! Ablation plot saved to:\n  {OUTPUT_IMAGE}")

if __name__ == "__main__":
    generate_ablation_plot()