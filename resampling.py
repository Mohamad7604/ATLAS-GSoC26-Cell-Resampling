import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

def main():
    print("Loading datasets...")
    # 1. LOAD & PROJECT DATA
    virt_df = pd.read_csv('virtual_events.csv')
    real_df = pd.read_csv('real_events.csv')

    # Born Projection formula: pt = pt_real + z_gluon, y = y_real
    real_df['pt'] = real_df['pt_real'] + real_df['z_gluon']
    real_df['y'] = real_df['y_real']

    # Combine both datasets
    combined_df = pd.concat([virt_df[['pt', 'y', 'weight']], 
                             real_df[['pt', 'y', 'weight']]], ignore_index=True)

    # 2. IMPLEMENT CELL RESAMPLING
    def resample_events(df):
        # Scaling factor for distance metric (sqrt(100) = 10)
        coords = df[['pt', 'y']].values
        coords[:, 1] *= 10  
        weights = df['weight'].values.copy()
        
        tree = cKDTree(coords)
        neg_indices = np.where(weights < 0)[0] 
        used_indices = set()

        for seed in neg_indices:
            if seed in used_indices: continue
            
            cell = [seed]
            sum_w = weights[seed]
            k = 2
            
            # Grow cell until total weight is >= 0
            while sum_w < 0:
                dist, neighbors = tree.query(coords[seed], k=k)
                for n in neighbors:
                    if n not in used_indices and n not in cell:
                        cell.append(n)
                        sum_w += weights[n]
                        if sum_w >= 0: break
                k += 1
                
            # Weight Redistribution Formula
            abs_w = np.abs(weights[cell])
            sum_abs = np.sum(abs_w)
            total_w = np.sum(weights[cell])
            
            for i in cell:
                weights[i] = (np.abs(weights[i]) / sum_abs) * total_w
                used_indices.add(i)
                
        df['weight_after'] = weights
        return df

    print("Running Cell Resampling...")
    resampled_df = resample_events(combined_df)

    # 3. VERIFICATION PLOTS 
    print("Generating Verification Plots...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # pT Distribution
    ax1.hist(resampled_df['pt'], bins=50, weights=resampled_df['weight'], alpha=0.5, label='Before Resampling')
    ax1.hist(resampled_df['pt'], bins=50, weights=resampled_df['weight_after'], histtype='step', color='red', label='After Resampling')
    ax1.set_title('$p_T$ Distribution')
    ax1.legend()

    # y Distribution
    ax2.hist(resampled_df['y'], bins=50, weights=resampled_df['weight'], alpha=0.5, label='Before Resampling')
    ax2.hist(resampled_df['y'], bins=50, weights=resampled_df['weight_after'], histtype='step', color='red', label='After Resampling')
    ax2.set_title('y (Rapidity) Distribution')
    ax2.legend()

    plt.savefig('verification_plots.png')
    print("Plots saved as 'verification_plots.png'. Process Complete.")

if __name__ == "__main__":
    main()
