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

    # 1. CRITICAL active-detection bugfix: Bimodal detection & fallback
    sorted_vals = sorted(values)
    min_val = sorted_vals[0]
    max_val = sorted_vals[-1]
    val_range = max_val - min_val

    # If the overall range is extremely narrow, or too few points, or no clear separation, treat all as active
    # Bimodal detection: sort values, look for a large relative gap separating a bottom cluster from the rest.
    # Let's inspect gaps between adjacent sorted values.
    # To avoid noise-induced micro-gaps, we can bin or look at larger differences relative to val_range.
    active_thresh = None
    if val_range < 1e-5:
        active_thresh = min_val - 1.0  # all active
    else:
        # Find maximum relative gap in the lower half of values
        max_gap = 0.0
        max_gap_idx = -1
        # Consider gaps up to median
        med_idx = n // 2
        for i in range(max(1, int(0.05 * n)), med_idx + 1):
            gap = sorted_vals[i] - sorted_vals[i-1]
            # Relative gap compared to local spacing or range
            if gap > max_gap:
                max_gap = gap
                max_gap_idx = i

        # Is this gap significant? E.g., gap is larger than 5% of range and larger than 3 * median gap
        # Or check if bottom cluster accounts for a large fraction (e.g. > 80%) of readings, meaning the rest is sparse, or vice-versa.
        # Let's use a robust heuristic: if max_gap > 0.03 * val_range and max_gap_idx > 0:
        # Check proportion of points below max_gap_idx
        frac_bottom = max_gap_idx / n
        if max_gap > 0.025 * val_range and 0.05 <= frac_bottom <= 0.85:
            # Low cluster exists below max_gap_idx
            # Threshold sits in that gap (e.g. midpoint or just above sorted_vals[max_gap_idx-1])
            active_thresh = sorted_vals[max_gap_idx - 1] + 0.5 * max_gap
        else:
            # Check if there's a dense low mode vs upper readings using histogram/percentile
            # If bottom 10% is very close to min_val and then rises smoothly, or if floor*1.5 works.
            # But prompt says: "for a series whose values sit in a high narrow band (e.g. all values 14.4-16.4), floor*1.5 ≈ 21.7 exceeds every reading... Correct semantics: readings are 'inactive' only when the machine is off, i.e. a distinct low-amplitude mode near the series minimum. New approach: if the low cluster (values within a small margin of the minimum) accounts for the large majority of readings OR there is no clear separation between a low mode and the rest (narrow overall range), treat ALL readings as active."
            # Let's check values near minimum: e.g. values within min_val + 0.1 * val_range
            low_cluster_count = sum(1 for v in values if v <= min_val + 0.15 * val_range)
            if low_cluster_count > 0.8 * n or val_range < 5.0 or (sorted_vals[int(0.1*n)] - min_val) < 0.2 * val_range:
                # Treat ALL readings as active (threshold below min_val)
                active_thresh = min_val - 1.0
            else:
                # Default threshold if some low values exist but didn't trigger gap
                floor = sorted_vals[max(0, int(0.1 * n))]
                median_val = sorted_vals[n // 2]
                active_thresh = max(floor * 1.2, min_val + 0.02 * max(1e-5, median_val - min_val))
                # If even this threshold excludes everything or leaves too few, fallback to all active
                if sum(1 for v in values if v > active_thresh) < 15 and n >= 15:
                    active_thresh = min_val - 1.0

    # Active mask and readings
    active_mask = [v > active_thresh for v in values]
    active_count = sum(active_mask)
    
    active_times = [timestamps[i] for i in range(n) if active_mask[i]]
    span = (active_times[-1] - active_times[0]) if active_times else 0.0

    # Glitch filter: isolated single readings deviating significantly from local median
    filtered_active = []
    for i in range(n):
        if not active_mask[i]:
            continue
        window_vals = [values[j] for j in range(max(0, i-3), min(n, i+4)) if active_mask[j]]
        if len(window_vals) >= 3:
            s_w = sorted(window_vals)
            loc_med = s_w[len(s_w)//2]
            if abs(values[i] - loc_med) > 4 * (max(1.0, abs(loc_med))):
                continue
        filtered_active.append(i)

    num_active_filtered = len(filtered_active)
    
    if num_active_filtered < 15 or span < 14.0:
        res = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        return

    # Pre-change baseline (first 25% of active filtered readings, at least 6 points)
    pre_count = max(6, len(filtered_active) // 4)
    pre_indices = filtered_active[:pre_count]
    pre_vals = [values[i] for i in pre_indices]
    pre_median = sorted(pre_vals)[len(pre_vals) // 2]

    # 2 & 3. Noise-adaptive thresholds: estimate noise sigma from median absolute deviation (MAD) of the pre-change baseline
    abs_devs = [abs(v - pre_median) for v in pre_vals]
    abs_devs.sort()
    mad = abs_devs[len(abs_devs) // 2] if abs_devs else 0.0
    noise_sigma = 1.4826 * mad
    if noise_sigma < 1e-5:
        # Fallback noise estimate from differences in pre_vals or small fixed value
        diffs = [abs(pre_vals[i] - pre_vals[i-1]) for i in range(1, len(pre_vals))]
        if diffs:
            diffs.sort()
            noise_sigma = diffs[len(diffs)//2] / 0.6745
        if noise_sigma < 1e-5:
            noise_sigma = max(0.01, 0.05 * abs(pre_median))

    # Noise margin for step / sustained rise / spike: e.g. 3.5 * noise_sigma
    noise_margin = max(3.5 * noise_sigma, 0.05 * max(1e-5, abs(pre_median)))

    # 4. Onset detection: CUSUM-style / first crossing of rolling baseline or smoothed values departing pre_median by noise margin
    # Let's compute a rolling median or smoothed values over active filtered indices to avoid single-point false triggers
    # Or CUSUM / first-crossing of rolling baseline
    w_size = max(3, len(filtered_active) // 20)
    
    smoothed_vals = {}
    for idx_pos, idx in enumerate(filtered_active):
        start_pos = max(0, idx_pos - w_size)
        end_pos = min(len(filtered_active), idx_pos + w_size + 1)
        chunk = sorted([values[filtered_active[j]] for j in range(start_pos, end_pos)])
        smoothed_vals[idx] = chunk[len(chunk) // 2]

    onset_idx = None
    consecutive_above = 0
    candidate_onset_idx = None

    for idx in filtered_active:
        s_val = smoothed_vals.get(idx, values[idx])
        if s_val > pre_median + noise_margin:
            if consecutive_above == 0:
                candidate_onset_idx = idx
            consecutive_above += 1
            if consecutive_above >= 3:  # confirmation of departure
                onset_idx = candidate_onset_idx
                break
        else:
            consecutive_above = 0
            candidate_onset_idx = None

    if onset_idx is None:
        res = {"label": "no_change", "onset_time": None}
    else:
        onset_time = timestamps[onset_idx]
        
        pre_onset_active = [i for i in filtered_active if timestamps[i] < onset_time]
        post_onset_active = [i for i in filtered_active if timestamps[i] >= onset_time]
        
        pre_span = (pre_onset_active[-1] - pre_onset_active[0]) if len(pre_onset_active) >= 2 else 0
        post_span = (post_onset_active[-1] - post_onset_active[0]) if len(post_onset_active) >= 2 else 0
        
        if len(pre_onset_active) < 6 or pre_span < 10.0 or len(post_onset_active) < 7 or post_span < 14.0:
            res = {"label": "insufficient_data", "onset_time": None}
        else:
            post_vals = [values[i] for i in post_onset_active]
            peak_val = max(post_vals)
            end_val = values[filtered_active[-1]]
            
            # Check spike_recovery vs step_stable vs sustained_rise
            # Spike recovery: hump rising several sigma above baseline that returns to baseline within the series (end_val close to pre_median)
            # Step stable / sustained rise: persistent level shift exceeding ~3-4 sigma that holds to the end of the series.
            recovered = (peak_val > pre_median + 3 * noise_sigma) and (abs(end_val - pre_median) < 2 * noise_sigma)
            
            if recovered:
                res = {"label": "spike_recovery", "onset_time": onset_time}
            else:
                # Check if sustained rise (continuing to rise in second half of post-onset) or step_stable
                mid_post = len(post_vals) // 2
                second_half_change = post_vals[-1] - post_vals[mid_post]
                if second_half_change > max(2 * noise_sigma, 0.15 * (peak_val - pre_median)):
                    res = {"label": "sustained_rise", "onset_time": onset_time}
                else:
                    res = {"label": "step_stable", "onset_time": onset_time}

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")

if __name__ == "__main__":
    solve()
