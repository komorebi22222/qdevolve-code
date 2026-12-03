"""Bounded factual feedback computed only from already evaluated training scenes."""
FIELDS = ("quality", "rho_reach", "mean_goal_distance", "rho_area", "rho_visit", "Var_NND",
          "tracking_error", "velocity_error", "motion_alignment", "mean_speed", "Var_spat",
          "d_maxmin", "connected_components", "d_proc", "center_error", "anchored_error",
          "bridge_endpoint_error", "bridge_max_gap", "d_error", "max_angular_gap",
          "r_achieve", "cluster_center_error", "collision_pairs", "instantaneous_success")


def rounded(row):
    return {k: round(float(row[k]), 5) for k in FIELDS if k in row}


def diagnostics(result):
    episodes = result.get("episodes", [])
    ordered = sorted(enumerate(episodes), key=lambda item: (item[1]["success"], item[1]["mean_quality"], -item[1]["collision_rate"]))
    return [dict(scene=i, success=bool(e["success"]), raw_success=bool(e["raw_success"]),
                 final=rounded(e), first_held_geometry_step=e.get("first_held_geometry_step"),
                 illegal_crossing=e.get("illegal_crossing"), contact_fraction=round(e["collision_rate"], 5),
                 temporal_samples=[dict(step=f["step"], metrics=rounded(f["metrics"])) for f in e.get("keyframes", [])])
            for i, e in ordered[:3]]
