#!/usr/bin/env python3
import json
import math
import os
import sys

def solve():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    
    # Find the .in file
    in_files = [f for f in os.listdir(input_dir) if f.endswith(".in")]
    if not in_files:
        return
    
    stem = os.path.splitext(in_files[0])[0]
    in_path = os.path.join(input_dir, f"{stem}.in")
    out_path = os.path.join(output_dir, f"{stem}.out")
    
    with open(in_path, "r", encoding="utf-8") as f:
        line = f.readline().strip()
    
    data = json.loads(line)
    timestamps = data["timestamps"]
    values = data["values"]
    
    n = len(timestamps)
    if n == 0:
        res = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        return

    # Basic stats for active/inactive separation
    sorted_vals = sorted(values)
    floor = sorted_vals[max(0, int(0.1 * n))]
    median_val = sorted_vals[n // 2]
    min_val = sorted_vals[0]
    
    # Active threshold
    active_thresh = max(floor * 1.5, min_val + 0.05 * max(1e-5, median_val - min_val))
    
    # Active mask and readings
    active_mask = [v > active_thresh for v in values]
    active_count = sum(active_mask)
    
    first_active_time = timestamps[0]
    last_active_time = timestamps[-1]
    
    active_times = [timestamps[i] for i in range(n) if active_mask[i]]
    if active_times:
        span = active_times[-1] - active_times[0]
    else:
        span = 0.0

    # Rule A & B checks
    # A: Fewer than 15 active readings. Exclude low inactive readings. Count glitches during active periods.
    # B: The last active time minus the first active time is less than 14 days.
    
    # Let's refine active identification with glitch removal for counting
    # Glitch filter: isolated single readings deviating significantly from local median
    filtered_active = []
    for i in range(n):
        if not active_mask[i]:
            continue
        # check local median around i
        window_vals = [values[j] for j in range(max(0, i-3), min(n, i+4)) if active_mask[j]]
        if len(window_vals) >= 3:
            s_w = sorted(window_vals)
            loc_med = s_w[len(s_w)//2]
            # if it's a huge spike or dip compared to local median
            if abs(values[i] - loc_med) > 4 * (loc_med + 1.0):
                # glitch
                continue
        filtered_active.append(i)

    num_active_filtered = len(filtered_active)
    
    if num_active_filtered < 15 or span < 14.0:
        # Check rule C:
        # C. A and B do not apply, and a clear upward departure only at the very end has 2 to 5 elevated active readings after excluding glitches.
        # But wait, rule C says "A and B do not apply". Here A or B DO apply (fewer than 15 or span < 14), so rule C doesn't trigger if A or B strictly fail due to count/span.
        # Wait, rule C says: "A and B do not apply, and a clear upward departure only at the very end has 2 to 5 elevated active readings after excluding glitches..."
        # If A or B apply, it's insufficient_data.
        res = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        return

    # Now we have enough active readings and span >= 14 days.
    # Let's analyze the series for trends: sustained_rise, step_stable, spike_recovery, no_change.
    
    # Compute rolling baseline or piecewise medians
    # Split into chunks or compute a moving median
    w_size = max(5, n // 20)
    baselines = []
    for i in range(n):
        start_idx = max(0, i - w_size)
        end_idx = min(n, i + w_size + 1)
        chunk = sorted([values[j] for j in range(start_idx, end_idx) if active_mask[j]])
        if chunk:
            baselines.append(chunk[len(chunk)//2])
        else:
            baselines.append(values[i])

    # Pre-change baseline (first 25% of active readings)
    pre_indices = filtered_active[:max(6, len(filtered_active)//4)]
    pre_vals = [values[i] for i in pre_indices]
    pre_median = sorted(pre_vals)[len(pre_vals)//2]
    pre_max = max(pre_vals)
    
    # Detect departure from pre_median
    onset_idx = None
    onset_time = None
    
    # Noise margin
    noise_margin = max(1.0, 0.2 * pre_median)
    
    # Scan for sustained rise or step or spike
    # Let's find first point where baseline stays above pre_median + noise_margin for multiple readings
    consecutive_above = 0
    candidate_onset_idx = None
    
    for i in range(len(filtered_active)):
        idx = filtered_active[i]
        val = values[idx]
        if val > pre_median + noise_margin:
            if consecutive_above == 0:
                candidate_onset_idx = idx
            consecutive_above += 1
            if consecutive_above >= 4:
                onset_idx = candidate_onset_idx
                break
        else:
            consecutive_above = 0
            candidate_onset_idx = None

    if onset_idx is None:
        res = {"label": "no_change", "onset_time": None}
    else:
        onset_time = timestamps[onset_idx]
        
        # Check post-onset group requirements:
        # "at least 6 strictly before true onset spanning at least 10 days, and at least 7 at or after onset spanning at least 14 days"
        pre_onset_active = [i for i in filtered_active if timestamps[i] < onset_time]
        post_onset_active = [i for i in filtered_active if timestamps[i] >= onset_time]
        
        pre_span = (pre_onset_active[-1] - pre_onset_active[0]) if len(pre_onset_active) >= 2 else 0
        post_span = (post_onset_active[-1] - post_onset_active[0]) if len(post_onset_active) >= 2 else 0
        
        if len(pre_onset_active) < 6 or pre_span < 10.0 or len(post_onset_active) < 7 or post_span < 14.0:
            res = {"label": "insufficient_data", "onset_time": None}
        else:
            # Distinguish spike_recovery, step_stable, sustained_rise
            # Check post-onset behavior
            post_vals = [values[i] for i in post_onset_active]
            peak_val = max(post_vals)
            end_val = values[filtered_active[-1]]
            
            # Did it recover?
            # Compare end of post-onset with pre-median
            if peak_val > pre_median + 2 * noise_margin and abs(end_val - pre_median) < noise_margin * 1.5:
                # Recovered fully or mostly
                res = {"label": "spike_recovery", "onset_time": onset_time}
            elif end_val > pre_median + noise_margin:
                # Does it keep rising or stay on plateau?
                # Check slope of second half of post-onset
                mid_post = len(post_vals) // 2
                second_half_slope = post_vals[-1] - post_vals[mid_post]
                if second_half_slope > noise_margin * 0.5:
                    res = {"label": "sustained_rise", "onset_time": onset_time}
                else:
                    res = {"label": "step_stable", "onset_time": onset_time}
            else:
                res = {"label": "no_change", "onset_time": None}
                onset_time = None
                res["onset_time"] = None

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")

if __name__ == "__main__":
    solve()
