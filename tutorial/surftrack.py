"""
surftrack.py - Run the SurfTrack tutorials from the Ocetrac documentation.

Script versions of the three SurfTrack notebooks at
https://ocetrac.readthedocs.io/en/latest/examples.html :

  1. tracker      - SurfTrack_tutorial
  2. temporal     - SurfTrack_tutorial_restricting_time_connectivity
  3. measures     - SurfTrack_measures_tutorial

The tutorials load CESM2-LE SST from NCAR's GLADE filesystem, so the default
data directory only exists on NCAR machines (Casper/Derecho). Point
``--data-dir`` at a local copy of the CESM2-LE monthly SST files to run
elsewhere.

Figures are saved to ``--outdir`` (default ``surftrack_figures/``); pass
``--show`` to also display them interactively.

Usage
-----
    python surftrack.py                       # run all three tutorials
    python surftrack.py tracker measures      # run a subset
    python surftrack.py --data-dir /path/to/SST --show
"""

# --- 1. Imports ---

import argparse
import os
import time
import warnings

import numpy as np
import xarray as xr

import cmocean
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
from scipy import ndimage

from ocetrac.SurfTrack import SurfTracker
from ocetrac.SurfTrack.tracker import label_temporal_neighbor, wrap_labels
from ocetrac.SurfTrack.measures.utils import (
    calculate_intensity_metrics,
    get_object_masks,
    run_shape_measures,
    run_motion_measures,
    run_temporal_measures,
    run_intensity_measures,
    process_objects_and_calculate_measures,
    lons_to_180,
)
from ocetrac.SurfTrack.measures.plotting import plot_displacement
from ocetrac.preprocessing.cesm2_lens_utils import get_ds_var
from ocetrac.preprocessing.preprocessing import calculate_anomalies_trend_features

warnings.filterwarnings("ignore", message=".*decode the variable.*")
warnings.filterwarnings("ignore", message=".*default value for data_vars.*")

DEFAULT_DATA_DIR = '/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/month_1/SST/'
TUTORIALS = ['tracker', 'temporal', 'measures']

# Common tracker settings shared by all tutorials
TRACKER_KWARGS = dict(
    radius            = 2,
    min_size_quartile = 0.25,
    min_area_cells    = 100,
    timedim           = 'time',
    xdim              = 'lon',
    ydim              = 'lat',
)

OUTDIR = 'surftrack_figures'
SHOW = False


def finish(fig, name):
    """Save a figure to OUTDIR and optionally show it."""
    if fig is None:
        fig = plt.gcf()
    path = os.path.join(OUTDIR, f'{name}.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    print(f"  [figure] {path}")
    if SHOW:
        plt.show()
    plt.close(fig)


def header(title):
    print()
    print('=' * 70)
    print(title)
    print('=' * 70)


# --- 2. Data loading + 3. Anomaly computation (shared by all tutorials) ---

def load_data(directory, ens_memb_index=0, n_timesteps=40):
    header('Data loading')
    var, comp = 'SST', 'atm'

    t0 = time.time()
    ds_hist, _ = get_ds_var(directory, var, comp, ens_memb_index)
    da_sst = ds_hist[var].sel(
        lat=slice(-65, 65),
        time=slice('1979-01', '2015-01')).compute()
    print(f"Loaded: {da_sst.dims}  {da_sst.shape}  ({time.time() - t0:.1f} s)")

    header('Anomaly computation')
    t0 = time.time()
    mean, trend, seas, features, anom = calculate_anomalies_trend_features(da_sst, 0.9)
    print(f"features shape: {features.shape}  ({features.nbytes/1e9:.2f} GB)  "
          f"({time.time() - t0:.1f} s)")

    # Subset to the first n_timesteps months for the tutorials
    features = features.isel(time=slice(n_timesteps))
    print(f"Tutorial subset: {features.shape}")

    # Anomaly temperature vs features
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    im1 = anom[30, :, :].plot.contourf(
        ax=ax1, levels=21, vmin=-2, vmax=2, cmap='RdBu_r', add_colorbar=False)
    ax1.set_title('SST anomaly at t=30')
    features[30, :, :].plot.contourf(
        ax=ax2, levels=21, vmin=-2, vmax=2, cmap='RdBu_r', add_colorbar=False)
    ax2.set_title('Features at t=30')
    cbar = plt.colorbar(im1, ax=[ax1, ax2], orientation='vertical', pad=0.05)
    cbar.set_label('Temperature anomaly (°C)', fontsize=10)
    finish(fig, '00_anom_vs_features')

    # --- 4. Build the ocean mask ---
    mask = xr.where(da_sst[0, :, :] == 0., 0., 1.)

    fig, ax = plt.subplots(figsize=(6, 4))
    mask.plot(ax=ax, cmap='Blues', add_colorbar=False)
    ax.set_title('Ocean mask  (1 = ocean, 0 = land)')
    finish(fig, '00_ocean_mask')

    return features, anom, mask


def count_per_timestep(result):
    return [
        len(np.unique(result.isel(time=t).values[
            ~np.isnan(result.isel(time=t).values)
        ]))
        for t in range(result.shape[0])
    ]


# =====================================================================
# Tutorial 1: SurfTrack_tutorial
# =====================================================================

def tutorial_tracker(features, mask):
    header('Tutorial 1: SurfTrack')

    # --- 5. Initialise and run the tracker ---
    t0 = time.time()
    tracker = SurfTracker(features, mask, positive=True, **TRACKER_KWARGS)
    result = tracker.run()
    tracker.summary()
    print(f"({time.time() - t0:.1f} s)")

    # --- 6. Attributes ---
    print("Attributes:")
    for k, v in result.attrs.items():
        print(f"  {k:<30} {v}")

    # --- 7. Run steps separately ---
    tracker2 = SurfTracker(features, mask, **TRACKER_KWARGS)

    # Step 1 — morphological cleaning + masking
    tracker2.clean()
    frac = float(tracker2.binary_clean.values.mean())
    print(f"Step 1 done — fraction flagged warm: {frac:.4f}")

    # Step 2 — area filtering
    tracker2.filter()
    print(f"Step 2 done — effective area threshold: {tracker2.min_area:.0f} cells")
    print(f"             initial objects: {tracker2.N_initial}")

    # Step 3 — 3-D connected-component labelling + date-line wrap
    tracker2.track()

    # Step 4 — package result
    tracker2.postprocess()
    print(f"Step 4 done — final events: {tracker2.n_events()}")

    # --- 8. Plotting and inspection ---
    timesteps = list(range(0, min(9, result.shape[0]), 3))
    vmax = int(np.nanmax(result.values))
    fig, axes = plt.subplots(1, len(timesteps), figsize=(5 * len(timesteps), 4))
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, timesteps):
        result.isel(time=t).plot(ax=ax, cmap='prism', vmin=1, vmax=vmax, add_colorbar=False)
        ax.set_title(str(result.time.values[t])[:7])
    plt.tight_layout()
    finish(fig, '01_surface_labels')

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(count_per_timestep(result), lw=1.5, color='steelblue')
    ax.set_xlabel('Timestep'); ax.set_ylabel('Active events')
    ax.set_title('Number of tracked surface heatwave events over time')
    plt.tight_layout()
    finish(fig, '01_events_per_timestep')

    durs = np.array(list(tracker.event_duration().values()))
    print(f"Total events        : {len(durs)}")
    print(f"Duration min/median/max : "
          f"{durs.min()} / {int(np.median(durs))} / {durs.max()}")
    print(f"  1 ts  : {(durs == 1).sum()}")
    print(f"  2 ts  : {(durs == 2).sum()}")
    print(f"  >= 3  : {(durs >= 3).sum()}")

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(durs, bins=range(1, durs.max() + 2), edgecolor='white', linewidth=0.5,
            color='steelblue')
    ax.set_xlabel('Duration (months)'); ax.set_ylabel('Count')
    ax.set_title('Event duration distribution')
    plt.tight_layout()
    finish(fig, '01_duration_hist')

    return result


# =====================================================================
# Tutorial 2: SurfTrack_tutorial_restricting_time_connectivity
# =====================================================================

def tutorial_temporal(features, mask):
    header('Tutorial 2: temporal-neighbour labelling and overlap threshold')

    # --- 5. Run method='temporal_neighbor' ---
    t0 = time.time()
    tracker_tn = SurfTracker(features, mask, method='temporal_neighbor',
                             contain_thresh=0.6, **TRACKER_KWARGS)
    result_tn = tracker_tn.run()
    tracker_tn.summary()
    print(f"({time.time() - t0:.1f} s)")
    print("Result attributes:")
    for k, v in result_tn.attrs.items():
        print(f"  {k:<30} {v}")

    # Run method='3d' (default) for comparison
    t0 = time.time()
    tracker_3d = SurfTracker(features, mask, method='3d', **TRACKER_KWARGS)
    result_3d = tracker_3d.run()
    tracker_3d.summary()
    print(f"({time.time() - t0:.1f} s)")
    print("Result attributes:")
    for k, v in result_3d.attrs.items():
        print(f"  {k:<30} {v}")

    # Method comparison summary
    n_tn = tracker_tn.n_events()
    n_3d = tracker_3d.n_events()
    print(f"{'Method':<30} {'Events':>8}")
    print("-" * 40)
    print(f"{'temporal_neighbor (thresh=0.6)':<30} {n_tn:>8}")
    print(f"{'3d':<30} {n_3d:>8}")
    print()
    print(f"temporal_neighbor finds {n_tn - n_3d:+d} events relative to 3d")
    print()
    print("Key difference:")
    print("  3d          : can bridge gaps diagonally → fewer, longer events")
    print("  temp. neigh.: gap of 1 timestep = new event → more, shorter events")

    # --- 6. Inspect intermediate steps ---
    tracker_tn = SurfTracker(features, mask, method='temporal_neighbor',
                             contain_thresh=0.6, **TRACKER_KWARGS)

    # Step 1 — morphological cleaning + masking
    tracker_tn.clean()
    fig, axes = plt.subplots(1, 4, figsize=(18, 3))
    for t, ax in enumerate(axes):
        ax.pcolormesh(features.isel(time=t).values, cmap='Blues', vmin=0, vmax=1)
        ax.pcolormesh(np.where(tracker_tn.binary_clean.isel(time=t).values, 1, np.nan),
                      cmap='Reds', alpha=0.5)
        ax.set_title(f't={t}')
    fig.suptitle('Step 1: binary_clean  (red = flagged warm cell)')
    plt.tight_layout()
    finish(fig, '02_step1_binary_clean')
    print(f"Fraction flagged: {float(tracker_tn.binary_clean.values.mean()):.4f}")

    # Labels before / after date-line wrap
    labels_unfilt, n_unfilt = label_temporal_neighbor(tracker_tn.binary_clean, contain_thresh=0.6)
    print("Before wrap:", np.unique(labels_unfilt[labels_unfilt > 0]))
    print("n =", n_unfilt)
    labels_wrapped, n_wrapped = wrap_labels(labels_unfilt.copy())
    print("After wrap:", np.unique(labels_wrapped[labels_wrapped > 0]))
    print("n =", n_wrapped)

    # Step 2 — area filtering
    tracker_tn.filter()
    fig, axes = plt.subplots(1, 4, figsize=(18, 3))
    for t, ax in enumerate(axes):
        ax.pcolormesh(tracker_tn.binary_filtered.isel(time=t).values, cmap='Blues')
        ax.set_title(f't={t}')
    fig.suptitle('Step 2: binary_filtered  (small objects removed)')
    plt.tight_layout()
    finish(fig, '02_step2_binary_filtered')
    print(f"Area threshold  : {tracker_tn.min_area:.0f} cells")
    print(f"Initial objects : {tracker_tn.N_initial}")
    print(f"Area stats — min: {float(tracker_tn.area.min()):.0f}  "
          f"median: {float(tracker_tn.area.median()):.0f}  "
          f"max: {float(tracker_tn.area.max()):.0f}")

    # Step 3 — labelling
    tracker_tn.track()
    n_raw = int(tracker_tn.labels_raw.max())
    cmap_raw = plt.colormaps.get_cmap('tab20').resampled(n_raw + 2)
    fig, axes = plt.subplots(1, 4, figsize=(18, 3))
    for t, ax in enumerate(axes):
        raw = tracker_tn.labels_raw[t].astype(float)
        ax.pcolormesh(np.where(raw > 0, raw, np.nan), cmap=cmap_raw, vmin=1, vmax=n_raw)
        ax.set_title(f't={t}')
    fig.suptitle('Step 3: labels_unfilt  (before date-line wrap)')
    plt.tight_layout()
    finish(fig, '02_step3_labels_raw')

    # Step 4 — postprocess
    tracker_tn.postprocess()
    n_ev = tracker_tn.n_events()
    cmap_ev = plt.colormaps.get_cmap('tab20').resampled(n_ev + 2)
    fig, axes = plt.subplots(1, 4, figsize=(18, 3))
    for t, ax in enumerate(axes):
        res = tracker_tn.result.isel(time=t).values
        ax.pcolormesh(res, cmap=cmap_ev, vmin=1, vmax=n_ev)
        ax.set_title(f't={t}')
    fig.suptitle(f'Step 4: final result  ({n_ev} events)')
    plt.tight_layout()
    finish(fig, '02_step4_result')

    # --- 7. Side-by-side maps ---
    lon, lat, mask_2d = mask.lon.values, mask.lat.values, mask.values
    n_colors = max(tracker_3d.n_events(), tracker_tn.n_events()) + 2
    cmap_cmp = plt.colormaps.get_cmap('prism').resampled(n_colors)

    def plot_labels_with_event_ids(ax, labels_2d, title):
        plot_data = np.where(labels_2d > 0, labels_2d.astype(float), np.nan)
        ax.pcolormesh(lon, lat, plot_data, cmap=cmap_cmp, vmin=1, vmax=n_colors)
        ax.pcolormesh(lon, lat, np.where(mask_2d == 0, 1, np.nan),
                      cmap='Greys', vmin=0, vmax=1, alpha=0.55)
        for event_id in np.unique(labels_2d[labels_2d > 0]):
            labeled_blobs, num_blobs = ndimage.label(labels_2d == event_id)
            for blob_id in range(1, num_blobs + 1):
                y_idx, x_idx = np.where(labeled_blobs == blob_id)
                if len(y_idx) > 0:
                    ax.text(float(lon[int(np.mean(x_idx))]), float(lat[int(np.mean(y_idx))]),
                            str(int(event_id)),
                            color='white', fontsize=8, fontweight='bold',
                            ha='center', va='center',
                            bbox=dict(boxstyle='circle,pad=0.1', facecolor='black',
                                      edgecolor='white', linewidth=1, alpha=0.75))
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('lon')

    rows = [
        (result_3d.values, "method='3d'"),
        (result_tn.values, "method='temporal_neighbor'  (contain_thresh=0.6)"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    for row, (labels, row_label) in enumerate(rows):
        for col in range(5):
            plot_labels_with_event_ids(axes[row, col], labels[col], f't={col}')
        axes[row, 0].set_ylabel(row_label, fontsize=9)
    fig.suptitle('Numbers = event IDs.  Same color = same event.  Grey = land.', fontsize=12)
    plt.tight_layout()
    finish(fig, '02_side_by_side')

    # --- 8. Events per timestep ---
    times = np.arange(result_tn.shape[0])
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(times, count_per_timestep(result_3d), label="method='3d'",
            color='steelblue', linewidth=1.5)
    ax.plot(times, count_per_timestep(result_tn), label="method='temporal_neighbor'",
            color='darkorange', linewidth=1.5)
    ax.set_xlabel('Timestep (months)')
    ax.set_ylabel('Active events')
    ax.set_title('Number of active events per timestep')
    ax.legend()
    plt.tight_layout()
    finish(fig, '02_events_per_timestep')

    # --- 9. Event duration distribution ---
    durs_tn = np.array(list(tracker_tn.event_duration().values()))
    durs_3d = np.array(list(tracker_3d.event_duration().values()))
    print(f"{'Method':<35} {'Events':>7}  {'min':>4}  {'median':>6}  {'max':>4}")
    print("-" * 65)
    print(f"{'temporal_neighbor (thresh=0.6)':<35} {len(durs_tn):>7}  "
          f"{durs_tn.min():>4}  {int(np.median(durs_tn)):>6}  {durs_tn.max():>4}")
    print(f"{'3d':<35} {len(durs_3d):>7}  "
          f"{durs_3d.min():>4}  {int(np.median(durs_3d)):>6}  {durs_3d.max():>4}")

    bins = range(1, max(durs_tn.max(), durs_3d.max()) + 2)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3), sharey=True)
    for ax, durs, label, color in [
        (axes[0], durs_3d, "method='3d'",               'steelblue'),
        (axes[1], durs_tn, "method='temporal_neighbor'", 'darkorange'),
    ]:
        ax.hist(durs, bins=bins, color=color, edgecolor='white', linewidth=0.5)
        ax.set_xlabel('Duration (months)')
        ax.set_ylabel('Count')
        ax.set_title(label)
    plt.suptitle('Event duration distribution')
    plt.tight_layout()
    finish(fig, '02_duration_hist')

    # --- 10. Sensitivity to contain_thresh ---
    thresholds = [0.0, 0.2, 0.4, 0.6, 0.8]
    event_counts = []

    # Clean + filter once, then reuse for every threshold
    base = SurfTracker(features, mask, method='temporal_neighbor',
                       contain_thresh=0.0, **TRACKER_KWARGS)
    base.clean()
    base.filter()

    for thresh in thresholds:
        t = SurfTracker(features, mask, method='temporal_neighbor',
                        contain_thresh=thresh, **TRACKER_KWARGS)
        t.binary_clean    = base.binary_clean
        t.binary_filtered = base.binary_filtered
        t.area            = base.area
        t.min_area        = base.min_area
        t.N_initial       = base.N_initial
        t.track()
        t.postprocess()
        event_counts.append(t.n_events())
        print(f"  contain_thresh={thresh:.1f}  →  {t.n_events()} events")
    print(f"  method='3d'         →  {n_3d} events")

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(thresholds, event_counts, 'o-', color='darkorange', linewidth=2, markersize=6)
    ax.axhline(n_3d, color='steelblue', linestyle='--', linewidth=1.5, label="method='3d'")
    ax.set_xlabel('contain_thresh')
    ax.set_ylabel('Events (after date-line wrap)')
    ax.set_title('Event count vs contain_thresh')
    ax.legend()
    plt.tight_layout()
    finish(fig, '02_contain_thresh_sensitivity')


# =====================================================================
# Tutorial 3: SurfTrack_measures_tutorial
# =====================================================================

def tutorial_measures(result, anom):
    header('Tutorial 3: SurfTrack measures')

    # --- 2. Recap ---
    event_ids = np.unique(result.values)
    event_ids = event_ids[~np.isnan(event_ids)]
    print(f"Total tracked events: {len(event_ids)}")
    print(f"Event IDs: {event_ids}")

    # --- 3. Select a region (North Pacific) ---
    upper_lat, lower_lat = 65, 5
    left_lon, right_lon = 150, 250
    result_NP = result.sel(lat=slice(lower_lat, upper_lat), lon=slice(left_lon, right_lon))
    var_notrend_NP = anom.sel(lat=slice(lower_lat, upper_lat), lon=slice(left_lon, right_lon))

    ids_NP = np.unique(result_NP.values)
    ids_NP = ids_NP[~np.isnan(ids_NP)]
    print(f"Events in North Pacific: {ids_NP}")

    # --- 4. Extract one event ---
    object_id = ids_NP[min(5, len(ids_NP) - 1)]
    print(f"Analysing event ID: {object_id}")
    event_binary, event_intensity = get_object_masks(result_NP, var_notrend_NP,
                                                      object_id=object_id)
    print(f"Active timesteps: {event_binary.time.shape[0]}")
    print(f"event_binary dims  : {event_binary.dims}")
    print(f"event_intensity dims: {event_intensity.dims}")

    # Event extent over first (up to) 5 active timesteps
    n_panels = min(5, event_intensity.time.shape[0])
    fig, axes = plt.subplots(n_panels, 1, figsize=(4, 1.6 * n_panels),
                             subplot_kw={'projection': ccrs.PlateCarree(central_longitude=180)})
    axes = np.atleast_1d(axes)
    for i, ax in enumerate(axes):
        contour = event_intensity[i, :, :].plot.contourf(
            ax=ax, transform=ccrs.PlateCarree(), cmap=cmocean.cm.balance,
            levels=17, vmin=-4, vmax=4, add_colorbar=False, extend='neither')
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray', alpha=0.5, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False
        ax.set_title(str(event_intensity.time[i].values)[:10], fontsize=10, pad=4)
    cbar_ax = fig.add_axes([0.15, -0.03, 0.7, 0.02])
    fig.colorbar(contour, cax=cbar_ax, orientation='horizontal').set_label('Intensity', fontsize=10)
    finish(fig, '03_event_extent')

    # --- 5. Shape measures ---
    lon_resolution_value = 111.320   # km per degree longitude
    lat_resolution_value = 110.574   # km per degree latitude

    shape_results = run_shape_measures(event_binary, lon_resolution_value, lat_resolution_value)
    print(f"Max spatial extent   : {shape_results['max_spatial_extent']:.0f} km²")
    print(f"Mean spatial extent  : {shape_results['mean_spatial_extent']:.0f} km²")
    print(f"Perimeters (km)      : {[f'{p:.0f}' for p in shape_results['perimeters']]}")
    print(f"Circularity          : {[f'{c:.3f}' if c is not None else 'nan' for c in shape_results['circularity']]}")
    print(f"Deformation          : {[f'{d:.3f}' for d in shape_results['deformation']]}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 3))
    axes[0].plot(shape_results['spatial_extents'], marker='o', ms=4, color='steelblue')
    axes[0].set_xlabel('Active timestep'); axes[0].set_ylabel('Area (km²)')
    axes[0].set_title(f'Event {int(object_id)} — spatial extent')
    axes[1].plot(shape_results['perimeters'], marker='o', ms=4, color='darkorange')
    axes[1].set_xlabel('Active timestep'); axes[1].set_ylabel('Perimeter (km)')
    axes[1].set_title(f'Event {int(object_id)} — perimeter')
    plt.tight_layout()
    finish(fig, '03_shape_measures')

    # --- 6. Motion measures (need longitudes in (-180, 180)) ---
    event_binary_180    = lons_to_180(event_binary.copy())
    event_intensity_180 = lons_to_180(event_intensity.copy())

    motion_results = run_motion_measures(event_binary_180, event_intensity_180)
    print(f"Centroids per timestep : {motion_results['num_centroids_per_timestep']}")
    print(f"Centroid displacements : "
          f"{[f'{d:.1f}' for d in motion_results['centroid_displacements_km']]} km")
    print("Centroid directionality:")
    for k, v in motion_results['centroid_directionality'].items():
        print(f"  {k:<20} {v}")
    print("COM directionality:")
    for k, v in motion_results['com_directionality'].items():
        print(f"  {k:<20} {v}")

    plot_displacement(motion_results['centroid_path'], event_intensity_180)
    finish(None, '03_centroid_displacement')

    # --- 7. Temporal measures ---
    temporal_results = run_temporal_measures(event_binary)
    print(f"Initial detection : {temporal_results['initial_detection_date']}")
    print(f"Duration          : {temporal_results['duration']} timesteps")

    # --- 8. Intensity measures ---
    intensity_results = run_intensity_measures(event_intensity)
    print(f"Max intensity            : {intensity_results['max_intensity']:.4f} °C")
    print(f"90th percentile (global) : "
          f"{float(intensity_results['percentile_90_intensity_timeseries'].max()):.4f} °C")

    full_metrics = calculate_intensity_metrics(event_intensity, quantile_threshold=0.9)
    print(f"Mean intensity           : {full_metrics['mean_intensity']:.4f} °C")
    print(f"Std intensity            : {full_metrics['std_intensity']:.4f} °C")

    fig, ax = plt.subplots(figsize=(9, 3))
    full_metrics['mean_intensity_timeseries'].plot(ax=ax, label='mean', color='steelblue')
    full_metrics['max_intensity_timeseries'].plot(ax=ax, label='max', color='firebrick')
    ax.set_title(f'Event {int(object_id)} — intensity over time')
    ax.set_ylabel('SST anomaly (°C)')
    ax.legend(); plt.tight_layout()
    finish(fig, '03_intensity_timeseries')

    # --- 9. One event, all measures at once ---
    measure_results = {
        'shape_measures':     run_shape_measures(event_binary, lon_resolution_value,
                                                 lat_resolution_value),
        'motion_measures':    run_motion_measures(event_binary_180, event_intensity_180),
        'temporal_measures':  run_temporal_measures(event_binary),
        'intensity_measures': run_intensity_measures(event_intensity),
    }
    print("All measures computed for event", int(object_id))
    print("Keys:", list(measure_results.keys()))

    # --- 10. Multiple events, multiple measures ---
    my_object_ids = list(ids_NP[:3])
    print("Processing event IDs:", my_object_ids)
    results_multi = process_objects_and_calculate_measures(
        my_object_ids,
        blobs          = result_NP,
        var_notrend    = var_notrend_NP,
        run_shape      = True,
        run_motion     = False,   # turn off motion for speed
        run_temporal   = True,
        run_intensity  = True,
        lon_resolution_value = lon_resolution_value,
        lat_resolution_value = lat_resolution_value,
    )

    print(f"{'Event ID':<12} {'Duration':>10} {'Max area (km²)':>16} {'Max intensity':>15}")
    print("-" * 56)
    for eid, res in results_multi.items():
        dur     = res['temporal_measures']['duration']
        maxarea = res['shape_measures']['max_spatial_extent']
        maxint  = res['intensity_measures']['max_intensity']
        print(f"{int(eid):<12} {dur:>10} {maxarea:>16.0f} {maxint:>15.4f}")


def main():
    global OUTDIR, SHOW

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('tutorials', nargs='*', metavar='TUTORIAL',
                        help=f"Which tutorials to run: {', '.join(TUTORIALS)} (default: all).")
    parser.add_argument('--data-dir', default=DEFAULT_DATA_DIR,
                        help='Directory of CESM2-LE monthly SST NetCDF files.')
    parser.add_argument('--ens-member', type=int, default=0, help='Ensemble member index.')
    parser.add_argument('--n-timesteps', type=int, default=40,
                        help='Number of months to track (default: 40).')
    parser.add_argument('--outdir', default=OUTDIR, help='Where to save figures.')
    parser.add_argument('--show', action='store_true', help='Display figures interactively.')
    args = parser.parse_args()

    tutorials = args.tutorials or TUTORIALS
    unknown = set(tutorials) - set(TUTORIALS)
    if unknown:
        parser.error(f"unknown tutorial(s): {', '.join(sorted(unknown))}")
    OUTDIR, SHOW = args.outdir, args.show
    if not SHOW:
        plt.switch_backend('Agg')
    os.makedirs(OUTDIR, exist_ok=True)

    if not os.path.isdir(args.data_dir):
        raise SystemExit(
            f"Data directory not found: {args.data_dir}\n"
            "The tutorials use CESM2-LE SST on NCAR GLADE. Run on an NCAR machine "
            "or pass --data-dir pointing at a local copy of the files.")

    features, anom, mask = load_data(args.data_dir, args.ens_member, args.n_timesteps)

    result = None
    if 'tracker' in tutorials or 'measures' in tutorials:
        result = tutorial_tracker(features, mask)
    if 'temporal' in tutorials:
        tutorial_temporal(features, mask)
    if 'measures' in tutorials:
        tutorial_measures(result, anom)


if __name__ == '__main__':
    main()
