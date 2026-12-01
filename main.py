#!/usr/bin/env python3
import json
import math
import os
import sys

def solve():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    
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

    # 1. Bimodal active/inactive separation & fallback
    sorted_vals = sorted(values)
    min_val = sorted_vals[0]
    max_val = sorted_vals[-1]
    val_range = max_val - min_val

    active_thresh = None
    if val_range < 1e-5:
        active_thresh = min_val - 1.0
    else:
        max_gap = 0.0
        max_gap_idx = -1
        med_idx = n // 2
        for i in range(max(1, int(0.05 * n)), med_idx + 1):
            gap = sorted_vals[i] - sorted_vals[i-1]
            if gap > max_gap:
                max_gap = gap
                max_gap_idx = i

        frac_bottom = max_gap_idx / n if n > 0 else 0
        if max_gap > 0.025 * val_range and 0.05 <= frac_bottom <= 0.85:
            active_thresh = sorted_vals[max_gap_idx - 1] + 0.5 * max_gap
        else:
            low_cluster_count = sum(1 for v in values if v <= min_val + 0.15 * val_range)
            if low_cluster_count > 0.8 * n or val_range < 5.0 or (sorted_vals[int(0.1*n)] - min_val) < 0.2 * val_range:
                active_thresh = min_val - 1.0
            else:
                floor = sorted_vals[max(0, int(0.1 * n))]
                median_val = sorted_vals[n // 2]
                active_thresh = max(floor * 1.2, min_val + 0.02 * max(1e-5, median_val - min_val))
                if sum(1 for v in values if v > active_thresh) < 15 and n >= 15:
                    active_thresh = min_val - 1.0

    active_mask = [v > active_thresh for v in values]
    active_times = [timestamps[i] for i in range(n) if active_mask[i]]
    act_full = [i for i in range(n) if active_mask[i]]
    span = (active_times[-1] - active_times[0]) if active_times else 0.0

    # Glitch filter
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

    # Robust noise sigma from high-frequency component: median absolute diff of consecutive active readings within stable windows
    consec_diffs = []
    for k in range(1, len(filtered_active)):
        idx1 = filtered_active[k-1]
        idx2 = filtered_active[k]
        if idx2 == idx1 + 1:
            consec_diffs.append(abs(values[idx2] - values[idx1]))
    
    if consec_diffs:
        consec_diffs.sort()
        mad_hf = consec_diffs[len(consec_diffs) // 2]
        noise_sigma = mad_hf / 0.6745
    else:
        noise_sigma = 0.0

    if noise_sigma < 1e-5:
        abs_devs = [abs(v - pre_median) for v in pre_vals]
        abs_devs.sort()
        mad = abs_devs[len(abs_devs) // 2] if abs_devs else 0.0
        noise_sigma = 1.4826 * mad
        if noise_sigma < 1e-5:
            diffs = [abs(pre_vals[i] - pre_vals[i-1]) for i in range(1, len(pre_vals))]
            if diffs:
                diffs.sort()
                noise_sigma = diffs[len(diffs)//2] / 0.6745
            if noise_sigma < 1e-5:
                noise_sigma = max(0.01, 0.05 * abs(pre_median))

    # Rolling median over active filtered indices (window ~5-9 readings, say w_roll = 3 or 4 -> span 7-9)
    w_roll = max(2, min(4, len(filtered_active) // 15))
    rolling_medians = {}
    for idx_pos, idx in enumerate(filtered_active):
        start_pos = max(0, idx_pos - w_roll)
        end_pos = min(len(filtered_active), idx_pos + w_roll + 1)
        chunk = sorted([values[filtered_active[j]] for j in range(start_pos, end_pos)])
        rolling_medians[idx] = chunk[len(chunk) // 2]

    departure_threshold = pre_median + 2.0 * noise_sigma

    def confirm_onset(idx):
        t0 = timestamps[idx]
        pre_i = [i for i in filtered_active if timestamps[i] < t0]
        post_i = [i for i in filtered_active if timestamps[i] >= t0]
        pre_span = (pre_i[-1] - pre_i[0]) if len(pre_i) >= 2 else 0
        post_span = (post_i[-1] - post_i[0]) if len(post_i) >= 2 else 0
        ok = len(pre_i) >= 6 and pre_span >= 10.0 and len(post_i) >= 7 and post_span >= 14.0
        return ok, post_i

    def rule_c_applies(idx):
        pos = filtered_active.index(idx)
        tail_cnt = sum(1 for j in filtered_active[pos:] if rolling_medians.get(j, values[j]) >= departure_threshold)
        if not (2 <= tail_cnt <= 5):
            return False
        first_elev = None
        for i in act_full:
            if i >= idx and values[i] >= departure_threshold:
                first_elev = i
                break
        if first_elev is None:
            return False
        last_pre = None
        for i in act_full:
            if i < first_elev:
                last_pre = i
        if last_pre is None:
            return False
        mid = 0.5 * (timestamps[last_pre] + timestamps[first_elev])
        return (timestamps[act_full[-1]] - mid) < 7.0

    def recovers(post_i):
        post_vals = [values[i] for i in post_i]
        peak_val = max(post_vals)
        end_val = values[filtered_active[-1]]
        return (peak_val > pre_median + 3 * noise_sigma) and (abs(end_val - pre_median) < 2 * noise_sigma)

    # Persistent-change onset: first departure that never returns to baseline
    onset_idx = None
    for idx_pos, idx in enumerate(filtered_active):
        rm = rolling_medians.get(idx, values[idx])
        if rm >= departure_threshold:
            sub_seq = filtered_active[idx_pos:]
            drops = sum(1 for j in sub_seq if rolling_medians.get(j, values[j]) < departure_threshold - 0.5 * noise_sigma)
            if drops <= max(1, int(0.05 * len(sub_seq))):
                onset_idx = idx
                break

    res = None
    if onset_idx is not None:
        # The baseline first departs at the start of the contiguous elevated
        # episode, not where the strict threshold is first cleared.
        pos = filtered_active.index(onset_idx)
        walk_thresh = departure_threshold - 0.5 * noise_sigma
        while pos > 0:
            prev_idx = filtered_active[pos - 1]
            if rolling_medians.get(prev_idx, values[prev_idx]) >= walk_thresh:
                pos -= 1
            else:
                break
        onset_idx = filtered_active[pos]
        onset_time = timestamps[onset_idx]
        ok, post_onset_active = confirm_onset(onset_idx)
        if ok:
            post_vals = [values[i] for i in post_onset_active]
            if recovers(post_onset_active):
                res = {"label": "spike_recovery", "onset_time": onset_time}
            else:
                last_quarter_post = post_vals[3 * len(post_vals) // 4:] if len(post_vals) >= 4 else post_vals
                lq_median = sorted(last_quarter_post)[len(last_quarter_post)//2]

                early_post = post_vals[:len(post_vals)//4] if len(post_vals) >= 4 else post_vals
                ep_median = sorted(early_post)[len(early_post)//2]

                climbing_amount = lq_median - ep_median
                total_rise = lq_median - pre_median

                if climbing_amount > max(2.5 * noise_sigma, 0.25 * total_rise) and (post_vals[-1] - post_vals[len(post_vals)//2] > 2 * noise_sigma):
                    res = {"label": "sustained_rise", "onset_time": onset_time}
                else:
                    res = {"label": "step_stable", "onset_time": onset_time}
        elif rule_c_applies(onset_idx):
            res = {"label": "insufficient_data", "onset_time": None}

    if res is None:
        # Spike episodes: a multi-reading, multi-day elevation that peaks and
        # then recovers fully or mostly toward the earlier baseline.
        runs = []
        cur = []
        for idx in filtered_active:
            rm = rolling_medians.get(idx, values[idx])
            if rm >= departure_threshold:
                cur.append(idx)
            else:
                if cur:
                    runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            if len(run) < 3 or (timestamps[run[-1]] - timestamps[run[0]]) < 2.0:
                continue
            after = filtered_active[filtered_active.index(run[-1]) + 1:]
            if not after:
                continue
            above = sum(1 for j in after if rolling_medians.get(j, values[j]) >= departure_threshold)
            if above > max(1, int(0.2 * len(after))):
                continue
            ok, post_i = confirm_onset(run[0])
            if ok and recovers(post_i):
                res = {"label": "spike_recovery", "onset_time": timestamps[run[0]]}
                break

    if res is None:
        res = {"label": "no_change", "onset_time": None}

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")

if __name__ == "__main__":
    solve()
