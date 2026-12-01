# John Molden - ME 596 - 4 tactor Faux data creation WITH PERTURBATION SETTINGS (30-Run Multi-Seed Batch Generator)
#Revised 11/20/2026 - Revison due to creating multiple datasets and creating 30 synthetic participants per Dr. Fitzsimons's advice. 


#Save a folder in advance for storing all datasets and Data_Manifest file for storing seeds. 
#====================================================================================

import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog
import os
import sys
import secrets #Going to use this to pull truly randomized seeds from OS entropy pool...

#Input number of runs and ideal tactor positions 
num_runs = 30
tactor_angles = np.array([0, 90, 180, 270])

#motor column names in my csv file, done as a list [] to just store information. 
motor_cols = [
    'Motor_0_(Angle_0)', 'Motor_1_(Angle_90)', 
    'Motor_2_(Angle_180)', 'Motor_3_(Angle_270)'
]

#Perceptual model inputs - 
base_noise_std = 10.92 #Standard deviation of biological perception (degrees)
perturbation_trial = 270 #Trial number where the armband slips

#Conditions of each dataset, creates a list [] of dictionaries {}....think of it as a stack of 5 folders. Each dictionary has the information inside of it that has named/labeled info. 
conditions = [
    {"name": "Unperturbed",        "num_trials": 270, "lapse_rate": 0.0, "apply_perturbation": False, "perturbation_shift": 0.0},
    {"name": "Perturbation_25deg", "num_trials": 540, "lapse_rate": 0.0, "apply_perturbation": True,  "perturbation_shift": 25.0},
    {"name": "Perturbation_45deg", "num_trials": 540, "lapse_rate": 0.0, "apply_perturbation": True,  "perturbation_shift": 45.0},
    {"name": "Perturbation_90deg", "num_trials": 540, "lapse_rate": 0.0, "apply_perturbation": True,  "perturbation_shift": 90.0},
    {"name": "Lapse_70pct",        "num_trials": 270, "lapse_rate": 0.7, "apply_perturbation": False, "perturbation_shift": 0.0},
]

root = tk.Tk() #Calls parent root window for selecting file in a later command
root.withdraw() #Removes the parent window


#Need folder set up for my master script to have a place to dump the outputs too. A folder will need to be creatd in advance. 
output_root = filedialog.askdirectory(
    title="Select Folder to save all 30-run synthetic datasets"
)

if not output_root:
    print("\nSave cancelled...exit script...")
    sys.exit()

manifest_path = os.path.join(output_root, "Dataset_Manifest.txt") #
manifest_lines = [
    "======================================================================",
    "   SYNTHETIC 4-TACTOR DATASET GENERATION MANIFEST (N = 30 RUNS)",
    "======================================================================",
    f"Base Gaussian Noise STD: {base_noise_std} deg",
    f"Perturbation Injection Trial: {perturbation_trial}",
    f"Runs per Condition: {num_runs} (Data Seeds: Randomly created and logged below)",
    ""
]

#Foor loop through each "folder" in the previously created dictionary. I only pull the information I want out, in this case I want each one. 
for cond in conditions: 
    cond_name = cond["name"] 
    num_trials = cond["num_trials"]
    lapse_rate = cond["lapse_rate"] #X% chance of a Whichmann-Hill cognitive lapse (bad data)
    apply_perturbation = cond["apply_perturbation"] #Set to False to generate a clean, unperturbed dataset
    perturbation_shift = cond["perturbation_shift"] #Degrees of rotation (simulating the armband slip)

    cond_dir = os.path.join(output_root, cond_name)
    os.makedirs(cond_dir, exist_ok=True)

    manifest_lines.append(f"--- Condition: {cond_name} | Trials: {num_trials} | Lapse: {lapse_rate*100:.0f}% | Perturbation: {apply_perturbation} (+{perturbation_shift} deg at Trial {perturbation_trial}) ---")

    for run_idx in range(num_runs):
        data_seed = secrets.randbelow(2**31 - 1) #Truly random seed per run, saved in filename and manifest, picks a number from 0 - 2147483646. Drawing from OS's entropy pool rather than a math formula...
        np.random.seed(data_seed) #Uses the randomly generated number as the seed - locks it to this number...

        #Generate random target angles
        intended_angles = np.random.uniform(0, 360, num_trials)

        #Initialize the motor duty cycle matrix
        X_data = np.zeros((num_trials, 4))

        for i, theta in enumerate(intended_angles):
            #Find the two adjacent bounding tactors for the phantom sensation
            lower_idx = int(theta // 90) % 4
            upper_idx = (lower_idx + 1) % 4
            
            #Calculate linear interpolation factor - Alle's equation - porportion of the distance to the 2nd motor in each pairing
            alpha = (theta % 90) / 90.0
            
            #Alle's equation for motor power portion
            X_data[i, lower_idx] = 1.0 - alpha
            X_data[i, upper_idx] = alpha

        #Simulate biological noise - Initialize percieved angles matrix
        perceived_angles = np.zeros(num_trials)

        for i, theta in enumerate(intended_angles):
            
            #Determine location of phantom sensation on arm
            physical_theta = theta
            if apply_perturbation and i >= perturbation_trial:
                physical_theta += perturbation_shift
                
            #Apply biological noise to signal
            if np.random.rand() < lapse_rate:
                #Lapse rate logic - randomized guesses for lapse rates
                perceived_angles[i] = np.random.uniform(0, 360)
            else:
                #Normal noise in human perception
                noisy_theta = physical_theta + np.random.normal(0, base_noise_std)
                perceived_angles[i] = noisy_theta % 360
        # -----------------------------------------

        #Format guesses to sine and cosine guesses
        y_sin = np.sin(np.deg2rad(perceived_angles))
        y_cos = np.cos(np.deg2rad(perceived_angles))

        #Save data
        df_dict = {col: X_data[:, j] for j, col in enumerate(motor_cols)}

        #Adding target variables
        df_dict['y_sin'] = y_sin
        df_dict['y_cos'] = y_cos

        #append columns
        df_dict['Hidden_Intended_Angle'] = intended_angles 
        df_dict['Hidden_Perceived_Angle'] = perceived_angles 

        df = pd.DataFrame(df_dict)

        csv_filename = f"{cond_name}_Run_{run_idx + 1:02d}_Seed_{data_seed}.csv"
        output_filename = os.path.join(cond_dir, csv_filename)
        df.to_csv(output_filename, index=False)

        manifest_lines.append(f"  Run {run_idx + 1:02d}: Data Seed = {data_seed} | File = {os.path.join(cond_name, csv_filename)}")

    manifest_lines.append("")
    print(f"Generated {num_runs} runs for condition: {cond_name} -> {cond_dir}")

#writes all of manifest_lines to a text file in one shot
with open(manifest_path, "w", encoding="utf-8") as f:
    f.write("\n".join(manifest_lines))

print(f"\n--- Synthetic Data Generation Complete ---")
print(f"Total datasets generated: {len(conditions) * num_runs} CSV files across {len(conditions)} conditions.")
print(f"Base Gaussian Noise: {base_noise_std}°")
print(f"Manifest with all random seeds saved to:\n{manifest_path}")