import csv
import random
import math
import os

# ==========================================
# USER CONFIGURATION SECTION
# ==========================================

# 1. How many design variations do you want to generate?
NUM_SAMPLES = 1500

# 2. Output filename
OUTPUT_FILE = "design_variations.csv"

# 3. CONSTRAINT SWITCHES
# Set to True to force MC_height_below_SWL == UC_height_below_SWL
LINK_HEIGHTS = True 

# 4. Define the Baseline values
BASELINE = {
    # Main Column
    "MC_radius": 3.25,
    "MC_height_above_SWL": 12.0,
    "MC_height_below_SWL": 18.0,
    "MC_thickness": 0.03,
    
    # Distance
    "distance": 28.87,
    
    # Offset Column
    "UC_radius": 6.0,
    "UC_height_above_SWL": 12.0,
    "UC_height_below_SWL": 18.0,
    "UC_thickness": 0.06,
    "BC_radius": 12.0,
    "BC_height": 6.0,
    "BC_thickness": 0.06,
    "Stiffener_thickness": 0.16,
    
    # Beam Profile (Integer: 1, 2, 3, or 4)
    "profile": 1,
    
    # --- BEAM DIMENSIONS (Combined Baselines) ---
    
    # Profile 1 (Hollow Tube)
    "circular_tube_thickness": 0.0175, 
    
    # Profile 2 (Solid Circle / Tube defined by diameter)
    "circle_diameter": 1.5, 
    
    # Profile 3 (Square)
    "square_edge": 1.5, 
    
    # Profile 4 (I-Beam / H-Beam)
    "base_width": 1.0,
    "depth": 1.0,
    "flange_thickness": 0.1,
    "web_thickness": 0.2
}

# 5. Define Constraints (Min/Max Ranges)
RANGES = {}
variation_percent = 0.3 # +/- 10% variation

for key, val in BASELINE.items():
    if key == "profile":
        continue
    
    # Calculate +/- 10%
    lower = val * (1 - variation_percent)
    upper = val * (1 + variation_percent)
    
    # Safety for 0 values
    if val == 0:
        lower = 0.0
        upper = 0.0
        
    RANGES[key] = (lower, upper)

# --- MANUAL OVERRIDES ---
# Allow profile to be 1, 2, 3, or 4
RANGES["profile"] = [1, 2, 3, 4] 

# ==========================================
# SAMPLING LOGIC
# ==========================================

def get_lhs_sample(n_samples, min_val, max_val):
    """ Generates N samples distributed evenly across the range (Latin Hypercube). """
    if min_val == max_val:
        return [min_val] * n_samples
        
    interval_size = (max_val - min_val) / n_samples
    samples = []
    for i in range(n_samples):
        segment_min = min_val + (i * interval_size)
        segment_max = min_val + ((i + 1) * interval_size)
        point = random.uniform(segment_min, segment_max)
        samples.append(point)
    random.shuffle(samples)
    return samples

def generate_design_table():
    print(f"Generating {NUM_SAMPLES} design points with Profile variations...")
    
    data_columns = {}
    
    # 1. Generate raw samples for all continuous variables
    for param, bounds in RANGES.items():
        if param == "profile":
            continue
        min_v, max_v = bounds
        data_columns[param] = get_lhs_sample(NUM_SAMPLES, min_v, max_v)

    # 2. Generate Profile choices
    allowed_profiles = RANGES["profile"]
    data_columns["profile"] = [random.choice(allowed_profiles) for _ in range(NUM_SAMPLES)]

    # 3. Define Parameter Groups for Logic
    # These lists define which parameters are "active" for which profile.
    beam_params_map = {
        1: ["circular_tube_thickness"],
        2: ["circle_diameter"],
        3: ["square_edge"],
        4: ["base_width", "depth", "flange_thickness", "web_thickness"]
    }
    
    # A set of ALL beam related parameters to check against
    all_beam_params = set()
    for p_list in beam_params_map.values():
        all_beam_params.update(p_list)

    # 4. Assemble rows and apply Constraints
    rows = []
    for i in range(NUM_SAMPLES):
        row = {}
        
        # --- ADD CASE ID ---
        row["ID"] = i + 1
        
        prof = data_columns["profile"][i]
        row["profile"] = prof
        
        # Get the list of valid parameters for this specific profile
        valid_params_for_profile = beam_params_map.get(prof, [])
        
        for param in BASELINE.keys():
            if param == "profile":
                continue
            
            val = data_columns[param][i]
            
            # --- BEAM PROFILE LOGIC ---
            # If the parameter is a beam parameter...
            if param in all_beam_params:
                # ...but it is NOT valid for the current profile...
                if param not in valid_params_for_profile:
                    # ...set it to 0.
                    val = 0
            
            row[param] = val

        # --- GEOMETRIC LINKING LOGIC ---
        if LINK_HEIGHTS:
            master_val = row["MC_height_below_SWL"]
            row["UC_height_below_SWL"] = master_val

        # Final rounding for clean CSV
        for key in row:
            if isinstance(row[key], float):
                row[key] = round(row[key], 5)

        rows.append(row)

    return rows

def write_csv(rows):
    if not rows:
        return

    # Define the EXACT header order requested, with Case_ID first
    headers = [
        "ID",                  # ID
        "MC_radius",                # P1
        "MC_height_above_SWL",      # P2
        "MC_height_below_SWL",      # P3
        "MC_thickness",             # P4
        "distance",                 # P5
        "UC_radius",                # P6
        "UC_height_above_SWL",      # P7
        "UC_height_below_SWL",      # P8
        "UC_thickness",             # P9
        "BC_radius",                # P10
        "BC_height",                # P11
        "BC_thickness",             # P12
        "Stiffener_thickness",      # P13
        "profile",                  # P88
        "circular_tube_thickness",  # P89
        "circle_diameter",          # P90
        "square_edge",              # P91
        "base_width",               # P92
        "depth",                    # P93
        "flange_thickness",         # P94
        "web_thickness"             # P95
    ]

    try:
        with open(OUTPUT_FILE, mode='w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Successfully wrote {len(rows)} variations to '{OUTPUT_FILE}'")
    except IOError as e:
        print(f"Error writing file: {e}")

if __name__ == "__main__":
    data = generate_design_table()
    write_csv(data)