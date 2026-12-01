# John Molden - ME 596 - 4 tactor perceputal models - 2D SGD+Armijo AND Sliding-Window Mixture MLE (L-BFGS-B). 
# Created on 11/14/2026 | Updated 11/23/2026 for N=30 Independent Matched-Seed Runs (df=29). Does multiple trials at once. 
# Created per advice from professor & intention to submit to a journal. More formal coding is meant to act as an easy all in 1 code repository that combines both of my previous individual scripts into 1 larger script. 

#Code does NOT contain any of the Faux data creation scripting as this is a separate script outside the scope of actually running the study. 
#=============================================Import modules for code & Initialize matrices============================================================

import numpy as np
import pandas as pd
import matplotlib as mt
import scipy as sc
import tkinter as tk
from tkinter import filedialog
import os
import re
import sys
import hashlib
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import linregress, ttest_rel, false_discovery_control
from scipy.spatial.distance import jensenshannon
from scipy.special import softmax
import time

#False just saves all SVGs and text metrics automatically - TRUE will have each graph pop up and pause the script
SHOW_PLOTS = False

#Standardized graph formatting specs, done as a dictionary due to labeled data... {}
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
    'axes.labelweight': 'bold',
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9.0,
    'figure.titlesize': 13
})

#T-junction pipeline trick - makes all print() go to both my screen AND my .txt file
#Class is like a bluprint to bundle data and actions together...
class TeeLogger:
    """Writes all print statements to both the terminal and a saved text file."""
    def __init__(self, filepath): #self.terminal = screen output, self.logfile = newly opened text file.
        self.terminal = sys.stdout 
        self.logfile = open(filepath, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.logfile.write(message)
    def flush(self):
        self.terminal.flush()
        self.logfile.flush()
    def close(self):
        self.logfile.close()

def save_and_show(fig_filename, output_folder):
    """Saves the current figure as an SVG and optionally displays it."""
    svg_path = os.path.join(output_folder, fig_filename)
    plt.savefig(svg_path, format='svg', bbox_inches='tight')
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()

# ========================== ATTEMPT RUNNING THE MATHEMATICAL MODEL (2D SGD + ARMIJO) ==========================================

def run_2d_sgd_armijo(X_data, Y_target_data, init_seed=42):
    #Initialize matrices for 4 tactors
    w = np.zeros((2,4)) 
    b = np.zeros((2,1))

    #Create initial guesses for w matrix
    angles = np.array([0, 90, 180, 270]) #4 tactor spacing around wristband - IN DEGREES

    w_ideal_sin = np.sin(np.deg2rad(angles))
    w_ideal_cos = np.cos(np.deg2rad(angles))

    w_ideal = np.array([w_ideal_sin, w_ideal_cos])

    #Add white noise to simulate uncertainty...
    np.random.seed(init_seed)
    noise = 0.35

    w = w_ideal + np.random.normal(0, noise, (2,4))

    w_initial = w.copy() #Saves a copy of the w matrix with noise for later plotting...

    split_idx = int(len(X_data) * 0.8) #Index marking the final 20% pre-update evaluation window

    Batch_Size = 30 
    Epochs_Per_Batch = 10  

    c1 = 1e-4 #relaxation parameter... new loss must be lower than the current loss by this parameter value.
    rho = 0.5 
    initial_alpha = 1.0  #Initial decay rate

    error_history = []
    loss_history = []
    execution_times = []

    perturbation_trial = 270
    w_post_pers = None
    b_post_pers = None

    def compute_loss(w_mat, b_vec, x_b, y_b):
        N = x_b.shape[0]
        y_pred = (w_mat @ x_b.T) + b_vec
        residual = y_pred - y_b.T
        return 0.5 / N * np.sum(residual ** 2)

    for start_idx in range(0, X_data.shape[0], Batch_Size):
        if start_idx == perturbation_trial:
            w_post_pers = w.copy()
            b_post_pers = b.copy()

        end_idx = min(start_idx + Batch_Size, X_data.shape[0])
        current_batch_size = end_idx - start_idx
        
        X_batch = X_data[start_idx:end_idx]
        Y_batch = Y_target_data[start_idx:end_idx]
        
        #Evaluates BEFORE updating (Fix from previous revisions of code - prequential test-then-train evaluation)
        pre_y_pred = (w @ X_batch.T) + b
        pre_error = pre_y_pred - Y_batch.T
        for j in range(current_batch_size):
            err_mag = np.linalg.norm(pre_error[:, j])
            err_deg = np.rad2deg(np.arccos(np.clip(1 - (err_mag**2)/2, -1.0, 1.0)))
            error_history.append(err_deg)

        batch_start_time = time.perf_counter() #Unused metric - previously was used to determine compatability with microcontrollers due to 2025 limitation...

        for epoch in range(Epochs_Per_Batch):
            Y_predicted = (w @ X_batch.T) + b
            error = Y_predicted - Y_batch.T  
            
            current_loss = 0.5 / current_batch_size * np.sum(error ** 2)
            
            grad_w = (error @ X_batch) / current_batch_size 
            grad_b = np.sum(error, axis=1, keepdims=True) / current_batch_size
            
            dir_deriv = -(np.sum(grad_w ** 2) + np.sum(grad_b ** 2)) #Not quite named properly...not a directional derivative but it was easier to keep the name to not break other logic downstream. 
            
            alpha = initial_alpha #Initial decay rate should be equal to the hyperparameter set...
            w_candidate = w - alpha * grad_w
            b_candidate = b - alpha * grad_b
            loss_candidate = compute_loss(w_candidate, b_candidate, X_batch, Y_batch)
            
            #Armijo condition - checks current loss against the new candidate loss before moving forward with the update. 
            #back track step if the armijo condition is not satisfied. 
            #prevents infinite while looping...
            while loss_candidate > current_loss + (c1 * alpha * dir_deriv) and alpha >= 1e-8:
                alpha *= rho  
                w_candidate = w - alpha * grad_w
                b_candidate = b - alpha * grad_b
                loss_candidate = compute_loss(w_candidate, b_candidate, X_batch, Y_batch)

            w = w_candidate
            b = b_candidate

            loss_history.append(loss_candidate)

        batch_end_time = time.perf_counter() 
        execution_times.append((batch_end_time - batch_start_time) * 1000) 

    # ========================== LATE-STAGE VALIDATION WINDOW (FINAL 20% PRE-UPDATE STREAM) ==========================================
    val_error_history = error_history[split_idx:]

    return {
        'error_history': np.array(error_history),
        'val_error_history': np.array(val_error_history),
        'loss_history': np.array(loss_history),
        'execution_times': np.array(execution_times),
        'w_initial': w_initial,
        'w_post_pers': w_post_pers,
        'b_post_pers': b_post_pers,
        'w_final': w,
        'b_final': b,
        'split_idx': split_idx,
        'init_seed': init_seed
    }

# ==================== ATTEMPT MATHEMATICAL MODEL - SLIDING-WINDOW MIXTURE MLE (L-BFGS-B) ====================

def negative_log_likelihood(params, X, Y_true_angles):
    w = params[0:8].reshape(2, 4) 
    b = params[8:10].reshape(2, 1)
    sigma = params[10] #Gaussian width (Attentive state)
    lapse_rate = params[11] #Uniform probability (Lapse state)
    
    #2D forward perceptual model
    Y_pred_2D = (w @ X.T) + b
    pred_angles = (np.rad2deg(np.arctan2(Y_pred_2D[0, :], Y_pred_2D[1, :]))) % 360
    errors = np.abs((pred_angles - Y_true_angles + 180) % 360 - 180)
    
    #Probability mixture model
    variance = sigma ** 2
    p_attentive = (1.0 / np.sqrt(2 * np.pi * variance)) * np.exp(-(errors ** 2) / (2 * variance))
    p_lapse = 1.0 / 360.0
    
    p_total = ((1.0 - lapse_rate) * p_attentive) + (lapse_rate * p_lapse)
    p_total = np.maximum(p_total, 1e-15) #Prevent log(0)
    
    return -np.sum(np.log(p_total))


def run_mixture_mle(X_data, Y_target_data, init_seed=42):
    #Extract target sine and cosine to match previous script structure, and reconstruct 0-360 degrees for NLL. 
    Y_angles = (np.rad2deg(np.arctan2(Y_target_data[:, 0], Y_target_data[:, 1]))) % 360

    split_idx = int(len(X_data) * 0.8) #Index marking the final 20% pre-update evaluation window

    # ==================== Faux online learning setup ====================

    #Set up 4 tactors 
    angles = np.array([0, 90, 180, 270])
    w_ideal_sin = np.sin(np.deg2rad(angles))
    w_ideal_cos = np.cos(np.deg2rad(angles))
    w_ideal = np.array([w_ideal_sin, w_ideal_cos])

    #Add noise - seeded for repeatability in study (matched seed with 2D SGD+Armijo)
    np.random.seed(init_seed)
    noise_scalar = 0.35 
    w_initial = w_ideal + np.random.normal(0, noise_scalar, (2,4))
    w_flat = w_initial.flatten()

    b_flat = np.zeros(2)
    prob_params = np.array([15.0, 0.10]) #Assume 15deg precision, 10% lapse rate initially

    current_params = np.concatenate([w_flat, b_flat, prob_params])
    bounds = [(None, None)] * 10 + [(1.0, 100.0), (0.001, 0.999)]

    Batch_Size = 30 
    Memory_Size = 150 #rolling memory buffer - FIFO

    train_error_history = []
    loss_history = []
    execution_times = []

    perturbation_trial = 270
    w_post_pers = None
    b_post_pers = None

    # ==================== ONLINE TRAINING LOOP ====================

    memory_X = []
    memory_Y = []

    for start_idx in range(0, len(X_data), Batch_Size):
        if start_idx == perturbation_trial:
            w_post_pers = current_params[0:8].reshape(2, 4).copy()
            b_post_pers = current_params[8:10].reshape(2, 1).copy()

        end_idx = min(start_idx + Batch_Size, len(X_data))
        current_batch_size = end_idx - start_idx
        
        X_batch = X_data[start_idx:end_idx]
        Y_batch = Y_angles[start_idx:end_idx]
        
        #Same as 2D SGD+Armijo - Evaulate BEFORE updating (prequential test-then-train evaluation)...
        current_w = current_params[0:8].reshape(2, 4)
        current_b = current_params[8:10].reshape(2, 1)
        
        Y_pred_2D = (current_w @ X_batch.T) + current_b
        pred_angles = (np.rad2deg(np.arctan2(Y_pred_2D[0, :], Y_pred_2D[1, :]))) % 360
        batch_errors = np.abs((pred_angles - Y_batch + 180) % 360 - 180)
        train_error_history.extend(batch_errors)
        
        #Convergence plotting - track NLL
        loss_history.append(negative_log_likelihood(current_params, X_batch, Y_batch))
        
        for i in range(current_batch_size):
            memory_X.append(X_batch[i])
            memory_Y.append(Y_batch[i])
            
        if len(memory_X) > Memory_Size:
            memory_X = memory_X[-Memory_Size:]
            memory_Y = memory_Y[-Memory_Size:]
            
        batch_start_time = time.perf_counter()
        
        result = minimize(
            negative_log_likelihood, 
            x0=current_params, 
            args=(np.array(memory_X), np.array(memory_Y)),
            bounds=bounds,
            method='L-BFGS-B'
        )
        
        batch_end_time = time.perf_counter()
        execution_times.append((batch_end_time - batch_start_time) * 1000)
        
        current_params = result.x

    # ==================== LATE-STAGE VALIDATION WINDOW (FINAL 20% PRE-UPDATE STREAM) ====================
    final_w = current_params[0:8].reshape(2, 4)
    final_b = current_params[8:10].reshape(2, 1)
    final_sigma = current_params[10]
    final_lapse = current_params[11]

    return {
        'error_history': np.array(train_error_history),
        'val_error_history': np.array(train_error_history[split_idx:]),
        'loss_history': np.array(loss_history),
        'execution_times': np.array(execution_times),
        'w_initial': w_initial,
        'w_post_pers': w_post_pers,
        'b_post_pers': b_post_pers,
        'w_final': final_w,
        'b_final': final_b,
        'final_sigma': final_sigma,
        'final_lapse': final_lapse,
        'split_idx': split_idx,
        'init_seed': init_seed
    }

# =============================== POST PROCESSING (RUN-LEVEL METRIC EXTRACTION) ======================================

def evaluate_convergence_phase(loss_array, is_mle=False):
    #Sustained Convergence Tracker (Matches 2026 absolute and relative criteria)
    window_size = 4 if is_mle else 10
    epoch_multiplier = 1 if is_mle else 10
    batch_size = 30
    absolute_convergence_threshold = 0.005 #Absolute slope < 0.005
    relative_convergence_threshold = 0.005 #Represents 0.5% change

    if len(loss_array) < window_size:
        return False, np.nan, np.nan, np.nan

    end_window = loss_array[-window_size:]
    end_slope, _, _, _, _ = linregress(range(window_size), end_window)
    end_mean = np.mean(end_window)
    end_pct = (abs(end_slope) / end_mean * 100.0) if end_mean != 0 else np.nan

    converged_epoch = None
    for i in range(len(loss_array) - window_size + 1):
        window = loss_array[i:i+window_size]
        slope, _, _, _, _ = linregress(range(window_size), window)
        #percent change - divide slop by mean of the window
        mean_loss = np.mean(window)
        percent_change = abs(slope) / mean_loss if mean_loss != 0 else 0
        #2026 Metric: slope absolute value < 0.005 OR percent change < 0.5%
        cond = (percent_change < relative_convergence_threshold) if is_mle else (abs(slope) < absolute_convergence_threshold or percent_change < relative_convergence_threshold)
        if cond:
            converged_epoch = i
            break

    if converged_epoch is not None:
        conv_trial = int((converged_epoch / epoch_multiplier) * batch_size)
        return True, conv_trial, abs(end_slope), end_pct
    return False, np.nan, abs(end_slope), end_pct


def extract_run_metrics(res, is_mle=False):
    angles = np.array([0, 90, 180, 270])
    err_arr = res['error_history']
    loss_hist = res['loss_history']
    split_idx = res['split_idx']
    val_errors = res['val_error_history']
    w_final = res['w_final']

    final_angles = (np.rad2deg(np.arctan2(w_final[0, :], w_final[1, :]))) % 360
    angular_shifts = (final_angles - angles + 180) % 360 - 180
    final_norms = np.linalg.norm(w_final, axis=0)

    metrics = {
        'first80_mean': float(np.mean(err_arr[:split_idx])),
        'val_mean': float(np.mean(val_errors)),
        'block1_mean': float(np.mean(err_arr[:270])),
        'pre_first20': float(np.mean(err_arr[0:20])),
        'pre_last20': float(np.mean(err_arr[250:270])),
        'mean_motor_shift': float(np.mean(angular_shifts)),
        'mean_vector_norm': float(np.mean(final_norms)),
        'motor2_angle': float(final_angles[2]),
        'avg_batch_ms': float(np.mean(res['execution_times'])),
        'final_angles': final_angles,
        'final_norms': final_norms,
    }

    if len(err_arr) >= 540:
        metrics['block2_mean'] = float(np.mean(err_arr[270:540]))
        metrics['post_first20'] = float(np.mean(err_arr[270:290]))
        metrics['post_last20'] = float(np.mean(err_arr[520:540]))
        epochs_at_270 = 9 if is_mle else 90
        conv_b1, conv_trial_b1, slope_b1, pct_b1 = evaluate_convergence_phase(loss_hist[:epochs_at_270], is_mle=is_mle)
        conv_b2, conv_trial_b2, slope_b2, pct_b2 = evaluate_convergence_phase(loss_hist[epochs_at_270:], is_mle=is_mle)
        metrics.update({
            'conv_b1': conv_b1, 'conv_trial_b1': conv_trial_b1, 'end_slope_b1': slope_b1, 'end_pct_b1': pct_b1,
            'conv_b2': conv_b2, 'conv_trial_b2': conv_trial_b2, 'end_slope_b2': slope_b2, 'end_pct_b2': pct_b2,
        })
    else:
        conv_b1, conv_trial_b1, slope_b1, pct_b1 = evaluate_convergence_phase(loss_hist, is_mle=is_mle)
        metrics.update({
            'conv_b1': conv_b1, 'conv_trial_b1': conv_trial_b1, 'end_slope_b1': slope_b1, 'end_pct_b1': pct_b1,
        })

    if is_mle:
        final_sigma = float(res['final_sigma'])
        final_lapse = float(res['final_lapse'])
        attentive_mask = val_errors <= (final_sigma * 2.5)
        val_att_mean = float(np.mean(val_errors[attentive_mask])) if np.any(attentive_mask) else np.nan
        metrics['final_sigma'] = final_sigma
        metrics['final_lapse_pct'] = final_lapse * 100.0
        metrics['val_attentive_mean'] = val_att_mean
        metrics['trapped_in_lapse'] = bool(final_lapse > 0.50)

    return metrics


def summarize_and_print_30runs(cond_name, sgd_runs, mle_runs, is_perturbation, is_lapse):
    n_runs = len(sgd_runs)
    df_stat = n_runs - 1
    ddof_val = 1 if n_runs > 1 else 0

    def arr(runs, key):
        return np.array([r[key] for r in runs], dtype=float)

    print(f"\n======================================================================")
    print(f"   MULTI-RUN AGGREGATE SUMMARY (N = {n_runs} INDEPENDENT RUNS, df = {df_stat})")
    print(f"   CONDITION: {cond_name}")
    print(f"======================================================================")

    for label, runs, is_mle in [
        ("2D SGD + Armijo Backtracking Line Search", sgd_runs, False),
        ("Sliding-Window Mixture MLE (L-BFGS-B)", mle_runs, True)
    ]:
        #convert back to circular mean across runs so angles near 0/360 deg do not wrap artificially
        ang_rad = np.deg2rad([r['final_angles'] for r in runs])
        circ_mean_angles = (np.rad2deg(np.arctan2(np.mean(np.sin(ang_rad), axis=0), np.mean(np.cos(ang_rad), axis=0)))) % 360

        print(f"\n----------------------------------------------------------------------")
        print(f"   MODEL: {label}")
        print(f"----------------------------------------------------------------------")
        print(f"  First 80% Online Stream Mean:      {np.mean(arr(runs, 'first80_mean')):.2f} ± {np.std(arr(runs, 'first80_mean'), ddof=ddof_val):.2f} deg")
        print(f"  Final 20% Validation Window Mean:  {np.mean(arr(runs, 'val_mean')):.2f} ± {np.std(arr(runs, 'val_mean'), ddof=ddof_val):.2f} deg")
        print(f"  Mean Motor Angular Shift (Final):  {np.mean(arr(runs, 'mean_motor_shift')):+.2f} ± {np.std(arr(runs, 'mean_motor_shift'), ddof=ddof_val):.2f} deg")
        print(f"  Mean Final Vector Norm:            {np.mean(arr(runs, 'mean_vector_norm')):.3f} ± {np.std(arr(runs, 'mean_vector_norm'), ddof=ddof_val):.3f}")
        print(f"  Final Learned Motor Angles Mean:   {np.round(circ_mean_angles, 2)}")
        print(f"  Average Batch Execution Time:      {np.mean(arr(runs, 'avg_batch_ms')):.4f} ± {np.std(arr(runs, 'avg_batch_ms'), ddof=ddof_val):.4f} ms")

        if is_mle:
            print(f"  Learned Human Precision (Sigma):   ±{np.mean(arr(runs, 'final_sigma')):.2f} ± {np.std(arr(runs, 'final_sigma'), ddof=ddof_val):.2f} deg")
            print(f"  Learned Lapse Rate (Lambda):       {np.mean(arr(runs, 'final_lapse_pct')):.2f}% ± {np.std(arr(runs, 'final_lapse_pct'), ddof=ddof_val):.2f}%")
            att_vals = arr(runs, 'val_attentive_mean')
            valid_att = att_vals[~np.isnan(att_vals)]
            if len(valid_att) > 0:
                att_ddof = 1 if len(valid_att) > 1 else 0
                print(f"  Attentive Final 20% Window Mean:   {np.mean(valid_att):.2f} ± {np.std(valid_att, ddof=att_ddof):.2f} deg (valid in {len(valid_att)}/{n_runs} runs)")
            if is_perturbation:
                trapped_cnt = sum(r['trapped_in_lapse'] for r in runs)
                print(f"  Runs Trapped in Lapse State (>50%): {trapped_cnt}/{n_runs}")

        if is_perturbation:
            b1 = arr(runs, 'block1_mean')
            b2 = arr(runs, 'block2_mean')
            pre_f20 = arr(runs, 'pre_first20')
            pre_l20 = arr(runs, 'pre_last20')
            post_f20 = arr(runs, 'post_first20')
            post_l20 = arr(runs, 'post_last20')

            t1, p1 = ttest_rel(pre_f20, pre_l20)
            t2, p2 = ttest_rel(pre_l20, post_f20)
            t3, p3 = ttest_rel(post_f20, post_l20)
            t4, p4 = ttest_rel(pre_l20, post_l20)
            p_adj = false_discovery_control([p1, p2, p3, p4], method='bh')
            dz1, dz2, dz3, dz4 = abs(t1)/np.sqrt(n_runs), abs(t2)/np.sqrt(n_runs), abs(t3)/np.sqrt(n_runs), abs(t4)/np.sqrt(n_runs)

            print(f"\n  --- Run-Level Window Means (Mean ± SD across N = {n_runs} runs) ---")
            print(f"    Block 1 Overall (Trials 1-270):      {np.mean(b1):.2f} ± {np.std(b1, ddof=ddof_val):.2f} deg")
            print(f"    Block 2 Overall (Trials 271-540):    {np.mean(b2):.2f} ± {np.std(b2, ddof=ddof_val):.2f} deg")
            print(f"    Pre-Pert First 20 (Trials 1-20):     {np.mean(pre_f20):.2f} ± {np.std(pre_f20, ddof=ddof_val):.2f} deg")
            print(f"    Pre-Pert Last 20 (Trials 251-270):   {np.mean(pre_l20):.2f} ± {np.std(pre_l20, ddof=ddof_val):.2f} deg")
            print(f"    Post-Pert First 20 (Trials 271-290): {np.mean(post_f20):.2f} ± {np.std(post_f20, ddof=ddof_val):.2f} deg")
            print(f"    Post-Pert Last 20 (Trials 521-540):  {np.mean(post_l20):.2f} ± {np.std(post_l20, ddof=ddof_val):.2f} deg")
            print(f"\n  --- Within-Model Paired t-Tests Across Runs (df = {df_stat}, BH-Adjusted) ---")
            print(f"    1. Initial Personalization (Pre F20 vs Pre L20):   t({df_stat}) = {t1:7.3f}, p = {p1:.6f}, p_adj = {p_adj[0]:.6f}, dz = {dz1:.3f}")
            print(f"    2. Immediate Disruption (Pre L20 vs Post F20):     t({df_stat}) = {t2:7.3f}, p = {p2:.6f}, p_adj = {p_adj[1]:.6f}, dz = {dz2:.3f}")
            print(f"    3. Post-Pert Recovery (Post F20 vs Post L20):      t({df_stat}) = {t3:7.3f}, p = {p3:.6f}, p_adj = {p_adj[2]:.6f}, dz = {dz3:.3f}")
            print(f"    4. Endpoint Equivalence (Pre L20 vs Post L20):     t({df_stat}) = {t4:7.3f}, p = {p4:.6f}, p_adj = {p_adj[3]:.6f}, dz = {dz4:.3f}")
            print(f"\n  --- Convergence Across N = {n_runs} Runs ---")
            print(f"    Block 1 Converged: {sum(r['conv_b1'] for r in runs)}/{n_runs} | End Slope: {np.nanmean(arr(runs, 'end_slope_b1')):.6f} ({np.nanmean(arr(runs, 'end_pct_b1')):.3f}%)")
            print(f"    Block 2 Converged: {sum(r['conv_b2'] for r in runs)}/{n_runs} | End Slope: {np.nanmean(arr(runs, 'end_slope_b2')):.6f} ({np.nanmean(arr(runs, 'end_pct_b2')):.3f}%)")
        else:
            b1 = arr(runs, 'block1_mean')
            pre_f20 = arr(runs, 'pre_first20')
            pre_l20 = arr(runs, 'pre_last20')
            t1, p1 = ttest_rel(pre_f20, pre_l20)
            dz1 = abs(t1) / np.sqrt(n_runs)
            print(f"\n  --- Run-Level Window Means (Mean ± SD across N = {n_runs} runs) ---")
            print(f"    Overall 270-Trial Mean Error:        {np.mean(b1):.2f} ± {np.std(b1, ddof=ddof_val):.2f} deg")
            print(f"    First 20 Trials (Trials 1-20):       {np.mean(pre_f20):.2f} ± {np.std(pre_f20, ddof=ddof_val):.2f} deg")
            print(f"    Last 20 Trials (Trials 251-270):     {np.mean(pre_l20):.2f} ± {np.std(pre_l20, ddof=ddof_val):.2f} deg")
            print(f"    Paired t-Test (First 20 vs Last 20): t({df_stat}) = {t1:7.3f}, p = {p1:.6f}, dz = {dz1:.3f}")
            print(f"    Converged Runs: {sum(r['conv_b1'] for r in runs)}/{n_runs} | End Slope: {np.nanmean(arr(runs, 'end_slope_b1')):.6f} ({np.nanmean(arr(runs, 'end_pct_b1')):.3f}%)")

    # --- BETWEEN-MODEL MATCHED-SEED COMPARISONS ACROSS N = 30 RUNS ---
    print(f"\n======================================================================")
    print(f"   BETWEEN-MODEL MATCHED-SEED COMPARISONS (2D SGD+Armijo vs. Mixture MLE, df = {df_stat})")
    print(f"======================================================================")
    sgd_delta_b1 = arr(sgd_runs, 'pre_first20') - arr(sgd_runs, 'pre_last20')
    mle_delta_b1 = arr(mle_runs, 'pre_first20') - arr(mle_runs, 'pre_last20')
    t_db1, p_db1 = ttest_rel(sgd_delta_b1, mle_delta_b1)
    print(f"  Block 1 Error Reduction (First 20 - Last 20):")
    print(f"    SGD+Armijo: {np.mean(sgd_delta_b1):+.2f} ± {np.std(sgd_delta_b1, ddof=ddof_val):.2f} deg | Mixture MLE: {np.mean(mle_delta_b1):+.2f} ± {np.std(mle_delta_b1, ddof=ddof_val):.2f} deg")
    print(f"    Matched-Seed Paired t-Test: t({df_stat}) = {t_db1:.3f}, p = {p_db1:.6f}, dz = {abs(t_db1)/np.sqrt(n_runs):.3f}")

    sgd_val = arr(sgd_runs, 'val_mean')
    mle_val = arr(mle_runs, 'val_mean')
    t_val, p_val = ttest_rel(sgd_val, mle_val)
    print(f"  Final 20% Validation Window Error (Unfiltered):")
    print(f"    SGD+Armijo: {np.mean(sgd_val):.2f} ± {np.std(sgd_val, ddof=ddof_val):.2f} deg | Mixture MLE: {np.mean(mle_val):.2f} ± {np.std(mle_val, ddof=ddof_val):.2f} deg")
    print(f"    Matched-Seed Paired t-Test: t({df_stat}) = {t_val:.3f}, p = {p_val:.6f}, dz = {abs(t_val)/np.sqrt(n_runs):.3f}")

    if is_perturbation:
        sgd_delta_b2 = arr(sgd_runs, 'post_first20') - arr(sgd_runs, 'post_last20')
        mle_delta_b2 = arr(mle_runs, 'post_first20') - arr(mle_runs, 'post_last20')
        t_db2, p_db2 = ttest_rel(sgd_delta_b2, mle_delta_b2)
        print(f"  Post-Perturbation Recovery Reduction (Post First 20 - Post Last 20):")
        print(f"    SGD+Armijo: {np.mean(sgd_delta_b2):+.2f} ± {np.std(sgd_delta_b2, ddof=ddof_val):.2f} deg | Mixture MLE: {np.mean(mle_delta_b2):+.2f} ± {np.std(mle_delta_b2, ddof=ddof_val):.2f} deg")
        print(f"    Matched-Seed Paired t-Test: t({df_stat}) = {t_db2:.3f}, p = {p_db2:.6f}, dz = {abs(t_db2)/np.sqrt(n_runs):.3f}")

        sgd_end = arr(sgd_runs, 'post_last20')
        mle_end = arr(mle_runs, 'post_last20')
        t_end, p_end = ttest_rel(sgd_end, mle_end)
        print(f"  Post-Perturbation Endpoint Error (Trials 521-540):")
        print(f"    SGD+Armijo: {np.mean(sgd_end):.2f} ± {np.std(sgd_end, ddof=ddof_val):.2f} deg | Mixture MLE: {np.mean(mle_end):.2f} ± {np.std(mle_end, ddof=ddof_val):.2f} deg")
        print(f"    Matched-Seed Paired t-Test: t({df_stat}) = {t_end:.3f}, p = {p_end:.6f}, dz = {abs(t_end)/np.sqrt(n_runs):.3f}")

# =============================== Visualizations ======================================

def plot_error_panel(ax, err_arr, model_title, is_lapse, final_sigma=None):
    ci_window = 20
    n_total = len(err_arr)
    split_idx = int(n_total * 0.8)
    perturbation_trial = 270

    if n_total >= 540:
        pre_err = err_arr[:perturbation_trial]
        post_err = err_arr[perturbation_trial:540]
        pre_x = np.arange(ci_window, perturbation_trial + 1)
        post_x = np.arange(perturbation_trial + ci_window, 541)

        pre_m = np.array([np.mean(pre_err[i - ci_window:i]) for i in range(ci_window, len(pre_err) + 1)])
        pre_ci = np.array([1.96 * np.std(pre_err[i - ci_window:i], ddof=1) / np.sqrt(ci_window) for i in range(ci_window, len(pre_err) + 1)])
        post_m = np.array([np.mean(post_err[i - ci_window:i]) for i in range(ci_window, len(post_err) + 1)])
        post_ci = np.array([1.96 * np.std(post_err[i - ci_window:i], ddof=1) / np.sqrt(ci_window) for i in range(ci_window, len(post_err) + 1)])

        ax.plot(pre_x, pre_m, color='#1f77b4', lw=2, label='Pre-Pert (20-Trial Mean)')
        ax.fill_between(pre_x, pre_m - pre_ci, pre_m + pre_ci, color='#1f77b4', alpha=0.20)
        ax.plot(post_x, post_m, color='#d95f02', lw=2, label='Post-Pert (20-Trial Mean)')
        ax.fill_between(post_x, post_m - post_ci, post_m + post_ci, color='#d95f02', alpha=0.20)
        ax.axvline(x=perturbation_trial, color='black', linestyle=':', lw=1.6, label='Perturbation (Trial 270)')
    else:
        pre_x = np.arange(ci_window, n_total + 1)
        pre_m = np.array([np.mean(err_arr[i - ci_window:i]) for i in range(ci_window, n_total + 1)])
        pre_ci = np.array([1.96 * np.std(err_arr[i - ci_window:i], ddof=1) / np.sqrt(ci_window) for i in range(ci_window, n_total + 1)])
        ax.plot(pre_x, pre_m, color='#1f77b4', lw=2, label='20-Trial Sliding Mean (±95% CI)')
        ax.fill_between(pre_x, pre_m - pre_ci, pre_m + pre_ci, color='#1f77b4', alpha=0.20)

    #Overlay Final 20% Pre-Update Validation Window Trials
    val_x = np.arange(split_idx + 1, n_total + 1)
    val_errs = err_arr[split_idx:]
    val_mean = np.mean(val_errs)

    if is_lapse and final_sigma is not None:
        att_mask = val_errs <= (2.5 * final_sigma)
        lapse_mask = ~att_mask
        ax.scatter(val_x[lapse_mask], val_errs[lapse_mask], color='gray', alpha=0.45, s=22, label='Val Trials (Isolated Lapses)')
        ax.scatter(val_x[att_mask], val_errs[att_mask], color='#2ca02c', alpha=0.85, s=28, label='Val Trials (Attentive: ≤2.5σ)')
        ax.hlines(val_mean, split_idx + 1, n_total, colors='dimgray', linestyles='-', lw=2.0, label=f'Unfiltered Val Mean ({val_mean:.1f}°)')
        if np.any(att_mask):
            att_mean = np.mean(val_errs[att_mask])
            ax.hlines(att_mean, split_idx + 1, n_total, colors='#2ca02c', linestyles='-', lw=2.2, label=f'Attentive Val Mean ({att_mean:.1f}°)')
    else:
        ax.scatter(val_x, val_errs, color='#ff7f0e', alpha=0.55, s=22, zorder=3, label='Val Trials (Final 20%)')
        ax.hlines(val_mean, split_idx + 1, n_total, colors='#b35806', linestyles='-', lw=2.2, zorder=4, label=f'Validation Mean ({val_mean:.1f}°)')

    ax.axhline(y=8.71, color='forestgreen', linestyle='--', lw=1.5, alpha=0.85, label='Noise Floor (8.71°)')
    ax.set_title(model_title)
    ax.set_xlabel('Trial Number')
    ax.set_ylabel('Directional Error (Degrees)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True, framealpha=0.95)
    ax.grid(True, linestyle=':', alpha=0.6)


def plot_30run_mean_panel(ax, all_err_matrix, model_title):
    """Plots the group-level mean trajectory across N=30 runs (±95% CI) with subtle gray shading over the Final 20% window."""
    n_runs, n_total = all_err_matrix.shape
    ci_window = 20
    split_idx = int(n_total * 0.8)
    perturbation_trial = 270
    ddof_val = 1 if n_runs > 1 else 0

    #Per professor - grey shading in the final 20% validation trials. 
    ax.axvspan(split_idx + 1, n_total, color='gray', alpha=0.14, zorder=1, label='Final 20% Validation Window')

    if n_total >= 540:
        pre_mat = np.array([[np.mean(row[i - ci_window:i]) for i in range(ci_window, perturbation_trial + 1)] for row in all_err_matrix])
        post_mat = np.array([[np.mean(row[perturbation_trial + i - ci_window:perturbation_trial + i]) for i in range(ci_window, 271)] for row in all_err_matrix])
        pre_x = np.arange(ci_window, perturbation_trial + 1)
        post_x = np.arange(perturbation_trial + ci_window, 541)

        pre_m, pre_ci = np.mean(pre_mat, axis=0), 1.96 * np.std(pre_mat, axis=0, ddof=ddof_val) / np.sqrt(n_runs)
        post_m, post_ci = np.mean(post_mat, axis=0), 1.96 * np.std(post_mat, axis=0, ddof=ddof_val) / np.sqrt(n_runs)

        ax.plot(pre_x, pre_m, color='#1f77b4', lw=2, zorder=3, label=f'Pre-Pert Mean (N={n_runs}, ±95% CI)')
        ax.fill_between(pre_x, pre_m - pre_ci, pre_m + pre_ci, color='#1f77b4', alpha=0.25, zorder=2)
        ax.plot(post_x, post_m, color='#d95f02', lw=2, zorder=3, label=f'Post-Pert Mean (N={n_runs}, ±95% CI)')
        ax.fill_between(post_x, post_m - post_ci, post_m + post_ci, color='#d95f02', alpha=0.25, zorder=2)
        ax.axvline(x=perturbation_trial, color='black', linestyle=':', lw=1.6, zorder=3, label='Perturbation (Trial 270)')
    else:
        mat = np.array([[np.mean(row[i - ci_window:i]) for i in range(ci_window, n_total + 1)] for row in all_err_matrix])
        x_vals = np.arange(ci_window, n_total + 1)
        m, ci = np.mean(mat, axis=0), 1.96 * np.std(mat, axis=0, ddof=ddof_val) / np.sqrt(n_runs)
        ax.plot(x_vals, m, color='#1f77b4', lw=2, zorder=3, label=f'Group Mean (N={n_runs}, ±95% CI)')
        ax.fill_between(x_vals, m - ci, m + ci, color='#1f77b4', alpha=0.25, zorder=2)

    ax.axhline(y=8.71, color='forestgreen', linestyle='--', lw=1.5, alpha=0.85, zorder=3, label='Noise Floor (8.71°)')
    ax.set_title(model_title)
    ax.set_xlabel('Trial Number')
    ax.set_ylabel('Directional Error (Degrees)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True, framealpha=0.95)
    ax.grid(True, linestyle=':', alpha=0.6)


def plot_loss_panel(ax, loss_arr, model_title, is_mle=False):
    ax.plot(loss_arr, color='purple', lw=2)
    if not is_mle:
        if len(loss_arr) > 90:
            ax.axvline(x=90, color='black', linestyle=':', lw=1.6, label='Perturbation (Epoch 90 / Trial 270)')
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=True, framealpha=0.95)
        ax.set_xlabel('Total Epochs (Parameter Updates)')
        ax.set_ylabel('Mean Squared Error (MSE) Loss')
        ax.set_yscale('log')
    else:
        if len(loss_arr) > 9:
            ax.axvline(x=9, color='black', linestyle=':', lw=1.6, label='Perturbation (Update 9 / Trial 270)')
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=True, framealpha=0.95)
        ax.set_xlabel('Total Batch Updates')
        ax.set_ylabel('Negative Log-Likelihood (NLL) Loss')
    ax.set_title(model_title)
    ax.grid(True, linestyle=':', alpha=0.6)


def annotate_bars_above_err(ax, rects, errs, fmt='{:.1f}°'):
    """Bold mean annotations above each cap"""
    max_y_seen = -np.inf
    min_y_seen = np.inf
    for rect, err in zip(rects, errs):
        h = rect.get_height()
        center_x = rect.get_x() + rect.get_width() / 2.0
        label_y = max(h, 0.0) + err
        ax.annotate(
            fmt.format(h),
            xy=(center_x, label_y),
            xytext=(0, 4),
            textcoords="offset points",
            ha='center',
            va='bottom',
            fontsize=9.5,
            fontweight='bold',
            zorder=5
        )
        max_y_seen = max(max_y_seen, label_y)
        min_y_seen = min(min_y_seen, h - err)
    return min_y_seen, max_y_seen

#=============================IMPORT DATA FOLDERS - BATCH EXECUTION ACROSS N=30 RUNS======================

root = tk.Tk() #Calls parent root window for selecting file in a later command
root.withdraw() #Removes the parent window

selected_dir = filedialog.askdirectory(
    title="Select Root Folder (All Conditions) OR a Single Condition Subfolder"
)

if not selected_dir:
    print("No folder was selected. Exiting script.")
    exit()

#Detect whether user picked a single condition folder (contains CSVs) or the parent root folder (contains subfolders of CSVs)
direct_csvs = sorted([f for f in os.listdir(selected_dir) if f.lower().endswith(".csv")])
condition_folders = []
if direct_csvs:
    condition_folders.append((os.path.basename(selected_dir), selected_dir))
else:
    for entry in sorted(os.listdir(selected_dir)):
        sub_path = os.path.join(selected_dir, entry)
        if os.path.isdir(sub_path) and not entry.startswith("Outputs"):
            sub_csvs = [f for f in os.listdir(sub_path) if f.lower().endswith(".csv")]
            if sub_csvs:
                condition_folders.append((entry, sub_path))

if not condition_folders:
    print("No CSV files found in the selected folder or its subfolders. Exiting.")
    exit()

output_dir = os.path.normpath(os.path.join(selected_dir, "Outputs_30Runs"))
os.makedirs(output_dir, exist_ok=True)

motor_cols = [
    'Motor_0_(Angle_0)', 'Motor_1_(Angle_90)', 
    'Motor_2_(Angle_180)', 'Motor_3_(Angle_270)'
]
y_target = ['y_sin', 'y_cos']

perturbation_summary_store = [] #Stores cross-perturbation comparison stats if multiple perturbation folders are run

for cond_name, folder_path in condition_folders:
    csv_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith(".csv")])
    n_runs = len(csv_files)
    ddof_val = 1 if n_runs > 1 else 0
    is_perturbation = "perturbation" in cond_name.lower()
    is_lapse = ("lapse" in cond_name.lower()) or ("70" in cond_name.lower())

    per_run_csv_path = os.path.join(output_dir, f"{cond_name}_PerRun_Metrics.csv")
    log_path = os.path.join(output_dir, f"{cond_name}_30Run_Metrics_Summary.txt")
    logger = TeeLogger(log_path)
    sys.stdout = logger #This line routes every print() through the Teelogger...

    print(f"======================================================================")
    print(f"   PROCESSING CONDITION: {cond_name} ({n_runs} CSV runs found)")
    print(f"   Saving SVGs and metrics to: {output_dir}")
    print(f"   Weight Initialization: Deterministic matched seed = (DataSeed + 1) mod (2^31 - 1)")
    print(f"======================================================================")

    sgd_run_metrics = []
    mle_run_metrics = []
    sgd_all_errors = []
    mle_all_errors = []
    per_run_rows = []

    example_res_sgd = None
    example_res_mle = None
    example_data_seed = "N/A"
    example_init_seed = None

    for run_idx, csv_name in enumerate(csv_files):
        csv_path = os.path.join(folder_path, csv_name)

        #Extract data seed from filename (e.g., Seed_101) and deterministically derive matched weight-init seed
        seed_match = re.search(r"Seed_(\d+)", csv_name)
        if seed_match:
            data_seed_str = seed_match.group(1)
            #W_0 noise stream statistically independent from the first draws of the CSV data generator with the +1 offset
            init_seed = (int(data_seed_str) + 1) % (2**31 - 1)
        else:
            data_seed_str = "N/A"
            #Deterministic filename hash fallback so runs remain 100% reproducible even without Seed_ in the filename
            init_seed = int(hashlib.sha256(csv_name.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)

        df = pd.read_csv(csv_path)
        X_data = df[motor_cols].to_numpy()
        Y_target_data = df[y_target].to_numpy()

        #Run both models on the selected dataset using matched weight initialization seed
        res_sgd = run_2d_sgd_armijo(X_data, Y_target_data, init_seed=init_seed)
        res_mle = run_mixture_mle(X_data, Y_target_data, init_seed=init_seed)

        if run_idx == 0:
            example_res_sgd = res_sgd
            example_res_mle = res_mle
            example_data_seed = data_seed_str
            example_init_seed = init_seed

        m_sgd = extract_run_metrics(res_sgd, is_mle=False)
        m_mle = extract_run_metrics(res_mle, is_mle=True)

        sgd_run_metrics.append(m_sgd)
        mle_run_metrics.append(m_mle)
        sgd_all_errors.append(res_sgd['error_history'])
        mle_all_errors.append(res_mle['error_history'])

        row = {
            'Run': run_idx + 1,
            'CSV_File': csv_name,
            'Data_Seed': data_seed_str,
            'Matched_Weight_Init_Seed': init_seed,
            'SGD_PreFirst20': m_sgd['pre_first20'],
            'SGD_PreLast20': m_sgd['pre_last20'],
            'SGD_Final20Pct': m_sgd['val_mean'],
            'SGD_MotorShift': m_sgd['mean_motor_shift'],
            'MLE_PreFirst20': m_mle['pre_first20'],
            'MLE_PreLast20': m_mle['pre_last20'],
            'MLE_Final20Pct': m_mle['val_mean'],
            'MLE_Attentive20Pct': m_mle['val_attentive_mean'],
            'MLE_MotorShift': m_mle['mean_motor_shift'],
            'MLE_Sigma': m_mle['final_sigma'],
            'MLE_LapsePct': m_mle['final_lapse_pct'],
        }
        if is_perturbation:
            row.update({
                'SGD_PostFirst20': m_sgd['post_first20'],
                'SGD_PostLast20': m_sgd['post_last20'],
                'MLE_PostFirst20': m_mle['post_first20'],
                'MLE_PostLast20': m_mle['post_last20'],
                'MLE_TrappedInLapse': m_mle['trapped_in_lapse'],
            })
        per_run_rows.append(row)
        print(f"  Run {run_idx+1:02d}/{n_runs} | DataSeed={data_seed_str} | InitSeed={init_seed} | SGD Val={m_sgd['val_mean']:.2f}° (Shift={m_sgd['mean_motor_shift']:+.1f}°) | MLE Val={m_mle['val_mean']:.2f}° (Shift={m_mle['mean_motor_shift']:+.1f}°, Lapse={m_mle['final_lapse_pct']:.1f}%)")

    #Save shareable per-run CSV table
    per_run_df = pd.DataFrame(per_run_rows)
    per_run_df.to_csv(per_run_csv_path, index=False)

    #Print full 30-run statistical report (df = N - 1 = 29)
    summarize_and_print_30runs(cond_name, sgd_run_metrics, mle_run_metrics, is_perturbation, is_lapse)

    sys.stdout = logger.terminal #Restores normal printing functionality. 
    logger.close()
    print(f"[Done] {cond_name}: 30-run stats saved to {log_path}")

    # ==================== GENERATE PLOTS FOR THIS CONDITION ====================
    err_sgd_ex, loss_sgd_ex = example_res_sgd['error_history'], example_res_sgd['loss_history']
    err_mle_ex, loss_mle_ex, sig_mle_ex = example_res_mle['error_history'], example_res_mle['loss_history'], example_res_mle['final_sigma']
    seed_tag = f"Data Seed {example_data_seed}" if example_data_seed != "N/A" else f"Init Seed {example_init_seed}"

    #Example training and validation curves (labeled with seed ID)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=(not is_lapse))
    plot_error_panel(axes[0], err_sgd_ex, f"2D SGD+Armijo: Directional Error ({seed_tag})", is_lapse)
    plot_error_panel(axes[1], err_mle_ex, f"Mixture MLE: Directional Error ({seed_tag})", is_lapse, final_sigma=sig_mle_ex)
    plt.tight_layout()
    save_and_show(f"{cond_name}_Run01_Error_SideBySide.svg", output_dir)

    #Example loss convergence curves (labeled with seed ID)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    plot_loss_panel(axes[0], loss_sgd_ex, f"2D SGD+Armijo: MSE Loss ({seed_tag})", is_mle=False)
    plot_loss_panel(axes[1], loss_mle_ex, f"Mixture MLE: NLL Loss ({seed_tag})", is_mle=True)
    plt.tight_layout()
    save_and_show(f"{cond_name}_Run01_Loss_SideBySide.svg", output_dir)

    #30 run mean trajectory curves, 95% CI and 20% validation grey shading
    sgd_err_mat = np.array(sgd_all_errors)
    mle_err_mat = np.array(mle_all_errors)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=(not is_lapse))
    plot_30run_mean_panel(axes[0], sgd_err_mat, f"2D SGD+Armijo: Group Mean Trajectory (N={n_runs} Runs)")
    plot_30run_mean_panel(axes[1], mle_err_mat, f"Mixture MLE: Group Mean Trajectory (N={n_runs} Runs)")
    plt.tight_layout()
    save_and_show(f"{cond_name}_30Run_MeanError_SideBySide.svg", output_dir)

    #Perturbation window bar plot, Mean +/- SEM 
    if is_perturbation:
        windows = [
            "Pre-Pert First 20\n(Trials 1–20)",
            "Pre-Pert Last 20\n(Trials 251–270)",
            "Post-Pert First 20\n(Trials 271–290)",
            "Post-Pert Last 20\n(Trials 521–540)",
            "Validation Window\n(Trials 433–540)"
        ]
        keys = ['pre_first20', 'pre_last20', 'post_first20', 'post_last20', 'val_mean']
        sgd_vals_list = [[r[k] for r in sgd_run_metrics] for k in keys]
        mle_vals_list = [[r[k] for r in mle_run_metrics] for k in keys]

        sgd_means = [np.mean(v) for v in sgd_vals_list]
        sgd_sems  = [np.std(v, ddof=ddof_val) / np.sqrt(n_runs) for v in sgd_vals_list]
        mle_means = [np.mean(v) for v in mle_vals_list]
        mle_sems  = [np.std(v, ddof=ddof_val) / np.sqrt(n_runs) for v in mle_vals_list]

        x = np.arange(len(windows))
        width = 0.35

        fig, ax = plt.subplots(figsize=(9.5, 5.4))
        rects1 = ax.bar(x - width/2, sgd_means, width, yerr=sgd_sems, capsize=5,
                        label='2D SGD+Armijo', color='#1f77b4', alpha=0.88, edgecolor='black', zorder=2)
        rects2 = ax.bar(x + width/2, mle_means, width, yerr=mle_sems, capsize=5,
                        label='Mixture MLE', color='#ff7f0e', alpha=0.88, edgecolor='black', zorder=2)

        ax.axhline(y=8.71, color='forestgreen', linestyle='--', lw=1.5, zorder=3, label='Theoretical Noise Floor (8.71°)')

        #Move labels cleanly above SEM error bar caps
        _, top1 = annotate_bars_above_err(ax, rects1, sgd_sems, fmt='{:.1f}°')
        _, top2 = annotate_bars_above_err(ax, rects2, mle_sems, fmt='{:.1f}°')

        ax.set_ylabel('Mean Directional Error ± SEM (Degrees)')
        ax.set_title(f'Directional Error Across 20-Trial Windows ({cond_name}, N={n_runs} Runs)')
        ax.set_xticks(x)
        ax.set_xticklabels(windows)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True, framealpha=0.95)
        ax.grid(axis='y', linestyle=':', alpha=0.6)

        ax.set_ylim(0, max(top1, top2) * 1.18)
        plt.tight_layout()
        save_and_show(f"{cond_name}_30Run_Window_BarPlot.svg", output_dir)

        #Data for cross perturbation plots
        deg_match = re.search(r"(\d+)deg", cond_name)
        target_deg = float(deg_match.group(1)) if deg_match else 25.0
        perturbation_summary_store.append({
            'deg': target_deg,
            'label': f"+{int(target_deg)}°",
            'n_runs': n_runs,
            'sgd_end_m': sgd_means[3], 'sgd_end_sem': sgd_sems[3],
            'mle_end_m': mle_means[3], 'mle_end_sem': mle_sems[3],
            'sgd_shift_m': np.mean([r['mean_motor_shift'] for r in sgd_run_metrics]),
            'sgd_shift_sem': np.std([r['mean_motor_shift'] for r in sgd_run_metrics], ddof=ddof_val) / np.sqrt(n_runs),
            'mle_shift_m': np.mean([r['mean_motor_shift'] for r in mle_run_metrics]),
            'mle_shift_sem': np.std([r['mean_motor_shift'] for r in mle_run_metrics], ddof=ddof_val) / np.sqrt(n_runs),
        })

# ==================== CROSS-PERTURBATION COMPARISON BAR PLOT (+25°, +45°, +90°) ====================
if len(perturbation_summary_store) > 1:
    perturbation_summary_store.sort(key=lambda d: d['deg'])
    labels = [d['label'] for d in perturbation_summary_store]
    n_pert_runs = perturbation_summary_store[0]['n_runs']
    x = np.arange(len(labels))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))

    #Post-Perturbation Final 20-Trial Error (± SEM)
    s_m = [d['sgd_end_m'] for d in perturbation_summary_store]
    s_sem = [d['sgd_end_sem'] for d in perturbation_summary_store]
    m_m = [d['mle_end_m'] for d in perturbation_summary_store]
    m_sem = [d['mle_end_sem'] for d in perturbation_summary_store]

    r1 = axes[0].bar(x - width/2, s_m, width, yerr=s_sem, capsize=5, label='2D SGD+Armijo', color='#1f77b4', alpha=0.88, edgecolor='black', zorder=2)
    r2 = axes[0].bar(x + width/2, m_m, width, yerr=m_sem, capsize=5, label='Mixture MLE', color='#ff7f0e', alpha=0.88, edgecolor='black', zorder=2)
    axes[0].axhline(y=8.71, color='forestgreen', linestyle='--', lw=1.5, zorder=3, label='Theoretical Noise Floor (8.71°)')

    _, top_a1 = annotate_bars_above_err(axes[0], r1, s_sem, fmt='{:.1f}°')
    _, top_a2 = annotate_bars_above_err(axes[0], r2, m_sem, fmt='{:.1f}°')

    axes[0].set_title(f'Post-Perturbation Endpoint Error (Trials 521–540, N={n_pert_runs})')
    axes[0].set_xlabel('Injected Physical Perturbation Magnitude')
    axes[0].set_ylabel('Mean Directional Error ± SEM (Degrees)')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True, framealpha=0.95)
    axes[0].grid(axis='y', linestyle=':', alpha=0.6)
    axes[0].set_ylim(0, max(top_a1, top_a2) * 1.18)

    #Learned motor coordinate shift vs perturbation
    ss_m = [d['sgd_shift_m'] for d in perturbation_summary_store]
    ss_sem = [d['sgd_shift_sem'] for d in perturbation_summary_store]
    ms_m = [d['mle_shift_m'] for d in perturbation_summary_store]
    ms_sem = [d['mle_shift_sem'] for d in perturbation_summary_store]
    targets = [d['deg'] for d in perturbation_summary_store]

    r3 = axes[1].bar(x - width/2, ss_m, width, yerr=ss_sem, capsize=5, label='2D SGD+Armijo', color='#1f77b4', alpha=0.88, edgecolor='black', zorder=2)
    r4 = axes[1].bar(x + width/2, ms_m, width, yerr=ms_sem, capsize=5, label='Mixture MLE', color='#ff7f0e', alpha=0.88, edgecolor='black', zorder=2)
    axes[1].plot(x, targets, 'ko--', lw=1.5, markersize=6, zorder=5, label='Target Physical Rotation')

    min_b1, top_b1 = annotate_bars_above_err(axes[1], r3, ss_sem, fmt='{:+.1f}°')
    min_b2, top_b2 = annotate_bars_above_err(axes[1], r4, ms_sem, fmt='{:+.1f}°')

    axes[1].set_title(f'Learned Motor Coordinate Shift at Trial 540 (N={n_pert_runs})')
    axes[1].set_xlabel('Injected Physical Perturbation Magnitude')
    axes[1].set_ylabel('Mean Learned Shift ± SEM (Degrees)')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True, framealpha=0.95)
    axes[1].grid(axis='y', linestyle=':', alpha=0.6)
    axes[1].set_ylim(min(-10, min(min_b1, min_b2) - 8), max(max(targets), top_b1, top_b2) * 1.20)

    plt.tight_layout()
    save_and_show("All_Perturbations_Comparison_BarPlot.svg", output_dir)
    print(f"[Done] Cross-perturbation comparison plot saved to {output_dir}")