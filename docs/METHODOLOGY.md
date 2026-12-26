# DRISHTI Surrogate Safety & Computer Vision Methodology

## 1. Camera Ground-Plane Calibration (Planar Homography)
DRISHTI maps pixel ground-contact coordinates $(u, v)$ (bottom-center of each detected bounding box) onto a planar metric road surface $(X, Y)$ in metres via a $3 \times 3$ homography matrix $H$ solved from $N \ge 4$ point correspondences:
- **Degenerate Geometry Rejection:** Rejects fewer than 4 points, duplicate points ($< 5\text{ px}$ or $< 0.1\text{ m}$), nearly collinear triples (normalized triangle area ratio $< 0.03$), ill-conditioned $H$ ($\kappa(H) > 10^7$), near-horizon singularities, self-intersecting ("bow-tie") corner orderings (inconsistent Jacobian determinant signs), and high RMS reprojection errors ($> 1.0\text{ m}$ or $> 25\text{ px}$).
- **Explicit Uncalibrated Safeguard:** When no valid homography is attached, physical coordinates (`world_x`, `world_y`), physical velocities (`speed_mps`), TTC, and PET remain `None` / withheld, and the interface explicitly runs in *Uncalibrated Pixel Mode*.

## 2. Rider vs. Pedestrian Disambiguation
Every COCO `person` bounding box $B_p$ is scored against each nearby two-wheeler (`motorcycle` / `bicycle`) bounding box $B_m$:
$$S_{\text{rider}} = 0.50 \cdot \min\left(1, \frac{\text{IoP}}{0.45}\right) + 0.30 \cdot S_{\text{horiz}} + 0.20 \cdot S_{\text{posture}}$$
- $S_{\text{rider}} \ge 0.55 \implies$ `motorcycle_rider` / `cyclist` (linked to mount track; excluded from self-conflict).
- $0.25 \le S_{\text{rider}} < 0.55 \implies$ `ambiguous_person_rider` (`uncertainty_flag = True`, escalated cautiously to `Insufficient evidence` unless corroborated).
- $S_{\text{rider}} < 0.25 \implies$ `pedestrian`.

## 3. Variable-$\Delta t$ ByteTrack Association
Using actual frame timestamps $t_k$, the 8D Kalman filter advances by true $\Delta t = t_k - t_{k-1}$. High-confidence detections ($\ge \tau_{\text{high}}$) match active/lost tracks first via IoU Hungarian assignment; low-confidence detections ($\tau_{\text{low}} \le c < \tau_{\text{high}}$) recover occluded vulnerable road users in Stage 2. Kalman-predicted gap points are marked `is_predicted = True` and flushed only upon re-acquisition.

## 4. Surrogate Safety Measures

### Time-to-Collision (TTC) and Time-to-Closest-Approach ($t_{\text{CPA}}$)
Given relative position $\Delta\mathbf{p} = \mathbf{p}_A - \mathbf{p}_B$, relative velocity $\Delta\mathbf{v} = \mathbf{v}_A - \mathbf{v}_B$, and combined safety envelope radius $R_{\text{sum}} = R_A + R_B$:
- **Zero relative velocity** ($\|\Delta\mathbf{v}\| < 0.05\text{ m/s}$): `ttc = None`, `t_cpa = None`.
- **Diverging trajectories** ($\Delta\mathbf{p}\cdot\Delta\mathbf{v} \ge 0$): negative closest-approach time, `ttc = None`.
- **Closest center distance** at $t_{\text{CPA}} = -\frac{\Delta\mathbf{p}\cdot\Delta\mathbf{v}}{\|\Delta\mathbf{v}\|^2}$ is $d_{\text{CPA}} = \|\Delta\mathbf{p} + t_{\text{CPA}}\Delta\mathbf{v}\|$.
- **Parallel or clearing pass** ($d_{\text{CPA}} > R_{\text{sum}}$): `predicted_separation = d_CPA`, **`ttc = None`** (no predicted collision).
- **Predicted envelope collision** ($d_{\text{CPA}} \le R_{\text{sum}}$): first-contact root of $\|\Delta\mathbf{p} + t\Delta\mathbf{v}\|^2 = R_{\text{sum}}^2$ gives $\text{TTC} \le t_{\text{CPA}}$.

### Post-Encroachment Time (PET)
Across both user-defined conflict polygons and automatically intersected swept trajectory corridors (buffered by $R_A, R_B$), exact entry/exit timestamps $[t_{\text{in}}, t_{\text{out}}]$ are linearly interpolated between actual timestamps:
- **Simultaneous occupancy:** overlapping intervals $\implies \text{PET} = 0.0\text{ s}$, `simultaneous_occupancy = True`.
- **Sequential crossing:** $\text{PET} = t_{\text{second,in}} - t_{\text{first,out}} > 0$.

### Provisional Risk Thresholds
Provisional, configurable thresholds informed by Hydén (1987), Allen et al. (1978), Gettman & Head (2003), Johnsson et al. (2018), and Kathuria & Vedagiri (2020):
- **Critical:** Simultaneous occupancy ($\text{PET}=0$) or $\text{TTC} \le 1.0\text{ s}$ or $\text{PET} \le 0.8\text{ s}$
- **High:** $\text{TTC} \le 1.5\text{ s}$ or $\text{PET} \le 1.5\text{ s}$
- **Moderate:** $\text{TTC} \le 2.5\text{ s}$ or $\text{PET} \le 2.5\text{ s}$
- **Low:** $\text{TTC} \le 4.0\text{ s}$ or $\text{PET} \le 4.0\text{ s}$
- **Insufficient evidence:** Uncalibrated video, $< 3$ direct observations, mean confidence $< 0.35$, or ambiguous rider state.
