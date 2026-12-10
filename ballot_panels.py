"""Year-trend performance figure: one panel per ballot (a/b/c).

Each dot is one repetition's AUROC (5-fold mean) for a ballot-year,
the black-edged circle is the mean over repetitions, and the line is an
OLS fit of all dots on year. The bottom-right corner gives the means of the
first and last survey year.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PANEL_ASPECT = 1  # panel height / width (1 = square)
BALLOT_COLORS = {'a': '#36684F', 'b': '#5E4A78', 'c': '#8A847C'}  # green-teal / aubergine / warm grey (avoids party blue/red)


def _extend_ylim(ylim, lowest):
    """Never clip run-level points: if any score is below the lower limit,
    lower it to the 0.1 step below the minimum."""
    if lowest < ylim[0]:
        return (np.floor(lowest * 10) / 10, ylim[1])
    return ylim


def _thin_frame(ax):
    """Closed frame on all four sides, thinner than the default spines."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
        sp.set_color('#333333')


def plot_ballot_panels(scores_path, title, out_path, model=None, metric='roc_auc_ovr',
                       ylabel='Average Score (AUROC)', ylim=(0.5, 1)):
    """Draw the 3-panel figure from an *_all_scores_weighted.parquet file."""
    s = pd.read_parquet(scores_path)
    s = s[s['metric'] == metric]
    if model is not None:
        s = s[s['model'] == model]
    if s.empty:
        raise ValueError(f'No rows for model={model}, metric={metric} in {scores_path}')
    unknown = set(s['ballot']) - set(BALLOT_COLORS)
    if unknown:
        raise ValueError(f'Ballots not drawn by this figure: {unknown} in {scores_path}')
    # A NaN score (e.g. AUROC undefined because a fold held one class) would make
    # np.polyfit return NaN and silently drop the OLS line, so drop and report it.
    n_nan = int(s['avg_score'].isna().sum())
    if n_nan:
        print(f'[{os.path.basename(out_path)}] dropped {n_nan} NaN run scores')
        s = s.dropna(subset=['avg_score'])
    s = s.assign(year=s['year'].astype(int))
    # never clip run-level points: extend the lower limit to the 0.1 below the minimum
    ylim = _extend_ylim(ylim, s['avg_score'].min())

    plt.style.use('seaborn-v0_8-white')
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), sharey=True)
    for ax, (b, color) in zip(axes, BALLOT_COLORS.items()):
        d = s[s['ballot'] == b]
        if not d.empty:
            x = d['year'] + rng.uniform(-0.3, 0.3, len(d))
            ax.scatter(x, d['avg_score'], s=26, color=color, alpha=0.55,
                       edgecolor='none', zorder=2)
            if d['year'].nunique() >= 2:
                slope, icpt = np.polyfit(d['year'], d['avg_score'], 1)
                xx = np.array([d['year'].min(), d['year'].max()])
                ax.plot(xx, icpt + slope * xx, color=color, linewidth=1.3, zorder=3)
            m = d.groupby('year')['avg_score'].mean()
            ax.scatter(m.index, m.values, s=34, color=color, edgecolor='black',
                       linewidth=0.9, zorder=4)
            # means of the first and last survey year, bottom-right corner
            y0, y1 = m.index.min(), m.index.max()
            ax.text(0.95, 0.05, f'{y0}: {m[y0]:.3f}\n{y1}: {m[y1]:.3f}', transform=ax.transAxes,
                    ha='right', va='bottom', fontsize=10.5, color='#222222', linespacing=1.5)
        ax.set_title(f'Ballot {b.upper()}', fontsize=14, pad=10)
        ax.set_xlim(1985, 2027)
        ax.set_xticks([1990, 2000, 2010, 2020])
        ax.set_ylim(*ylim)
        ax.set_box_aspect(PANEL_ASPECT)
        ax.grid(False)
        _thin_frame(ax)
    axes[0].set_ylabel(ylabel, fontsize=12)
    axes[1].set_xlabel('Year', fontsize=12)
    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"'{out_path}' saved")


def _load_auc(scores_path, model, metric):
    s = pd.read_parquet(scores_path)
    s = s[(s['metric'] == metric) & (s['model'] == model)]
    if s.empty:
        raise ValueError(f'No rows for model={model}, metric={metric} in {scores_path}')
    unknown = set(s['ballot']) - set(BALLOT_COLORS)
    if unknown:
        raise ValueError(f'Ballots not drawn by this figure: {unknown} in {scores_path}')
    n_nan = int(s['avg_score'].isna().sum())
    if n_nan:
        print(f'[{os.path.basename(scores_path)}] dropped {n_nan} NaN run scores')
        s = s.dropna(subset=['avg_score'])
    return s.assign(year=s['year'].astype(int))


def plot_category_panels(scores_paths, reference_path, title, out_path, model='XGBoost',
                         metric='roc_auc_ovr', ylabel='Average Score (AUROC)', ylim=(0.5, 1),
                         reference_label='Final (all 40 features)'):
    """One panel per feature set (scores_paths = {panel title: scores parquet}).

    Dots = AUROC of each ballot x repetition, coloured by ballot. Black-edged circle =
    mean over ballots and repetitions; dark line = OLS fit of the per-repetition ballot
    means on year. Grey dashed line = yearly mean of the reference model (same in every panel).
    """
    data = {lab: _load_auc(p, model, metric) for lab, p in scores_paths.items()}
    ref = _load_auc(reference_path, model, metric).groupby('year')['avg_score'].mean()
    ylim = _extend_ylim(ylim, min(d['avg_score'].min() for d in data.values()))

    mean_color = '#3F3F46'
    plt.style.use('seaborn-v0_8-white')
    rng = np.random.default_rng(0)
    n = len(data)
    fig, axes = plt.subplots(1, n, figsize=(3.9 * n, 5.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (lab, s) in zip(axes, data.items()):
        ax.plot(ref.index, ref.values, linestyle='--', color='#9A9A9A', linewidth=1.2, zorder=1)
        for b, color in BALLOT_COLORS.items():
            q = s[s['ballot'] == b]
            ax.scatter(q['year'] + rng.uniform(-0.3, 0.3, len(q)), q['avg_score'], s=12,
                       color=color, alpha=0.35, edgecolor='none', zorder=2)
        per_run = s.groupby(['year', 'run'])['avg_score'].mean().reset_index()
        if per_run['year'].nunique() >= 2:
            slope, icpt = np.polyfit(per_run['year'], per_run['avg_score'], 1)
            xx = np.array([per_run['year'].min(), per_run['year'].max()])
            ax.plot(xx, icpt + slope * xx, color=mean_color, linewidth=1.3, zorder=3)
        m = per_run.groupby('year')['avg_score'].mean()
        ax.scatter(m.index, m.values, s=30, color=mean_color, edgecolor='black',
                   linewidth=0.9, zorder=4)
        ax.set_title(lab, fontsize=13, pad=10)
        ax.set_xlabel('Year', fontsize=11)
        ax.set_xlim(1985, 2027)
        ax.set_xticks([1990, 2000, 2010, 2020])
        ax.set_ylim(*ylim)
        ax.set_box_aspect(PANEL_ASPECT)
        ax.grid(False)
        _thin_frame(ax)
    axes[0].set_ylabel(ylabel, fontsize=12)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], linestyle='--', color='#9A9A9A', linewidth=1.2, label=reference_label)]
    handles += [Line2D([], [], marker='o', linestyle='none', markersize=6, color=c, alpha=0.6,
                       label=f'Ballot {b.upper()}') for b, c in BALLOT_COLORS.items()]
    handles += [Line2D([], [], marker='o', linestyle='none', markersize=6, color=mean_color,
                       markeredgecolor='black', label='Mean over ballots')]
    fig.suptitle(title, fontsize=16)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.005),
               ncol=len(handles), frameon=False, fontsize=10, columnspacing=1.8)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"'{out_path}' saved")


OVERLAY_COLORS = ['#C08A2E', '#4A4A4A', '#9C6B98']  # ochre / charcoal / muted mauve (avoid ballot colours and party blue/red)


def plot_overlay_panels(scores_paths, title, out_path, reference_path=None, model='XGBoost',
                        metric='roc_auc_ovr', ylabel='Average Score (AUROC)', ylim=(0.5, 1),
                        reference_label='Final (all 40 features)'):
    """One square panel per ballot; several feature sets overlaid in each panel
    (scores_paths = {legend label: scores parquet}).

    Per feature set: dots = AUROC of each repetition, black-edged circle = mean over
    repetitions, line = OLS fit of all dots on year. Optional grey dashed line = yearly
    mean of the reference model for that ballot.
    """
    if len(scores_paths) > len(OVERLAY_COLORS):
        raise ValueError(f'At most {len(OVERLAY_COLORS)} feature sets')
    data = {lab: _load_auc(p, model, metric) for lab, p in scores_paths.items()}
    ref = _load_auc(reference_path, model, metric) if reference_path else None
    ylim = _extend_ylim(ylim, min(d['avg_score'].min() for d in data.values()))

    plt.style.use('seaborn-v0_8-white')
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.3), sharey=True)
    for ax, b in zip(axes, BALLOT_COLORS):
        if ref is not None:
            r = ref[ref['ballot'] == b].groupby('year')['avg_score'].mean()
            ax.plot(r.index, r.values, linestyle='--', color='#9A9A9A', linewidth=1.2, zorder=1)
        for (lab, s), color in zip(data.items(), OVERLAY_COLORS):
            d = s[s['ballot'] == b]
            if d.empty:
                continue
            ax.scatter(d['year'] + rng.uniform(-0.3, 0.3, len(d)), d['avg_score'], s=14,
                       color=color, alpha=0.35, edgecolor='none', zorder=2)
            if d['year'].nunique() >= 2:
                slope, icpt = np.polyfit(d['year'], d['avg_score'], 1)
                xx = np.array([d['year'].min(), d['year'].max()])
                ax.plot(xx, icpt + slope * xx, color=color, linewidth=1.4, zorder=3)
            m = d.groupby('year')['avg_score'].mean()
            ax.scatter(m.index, m.values, s=30, color=color, edgecolor='black',
                       linewidth=0.8, zorder=4)
        ax.set_title(f'Ballot {b.upper()}', fontsize=14, pad=10)
        ax.set_xlim(1985, 2027)
        ax.set_xticks([1990, 2000, 2010, 2020])
        ax.set_ylim(*ylim)
        ax.set_box_aspect(PANEL_ASPECT)
        ax.grid(False)
        _thin_frame(ax)
    axes[0].set_ylabel(ylabel, fontsize=12)
    axes[1].set_xlabel('Year', fontsize=12)

    from matplotlib.lines import Line2D
    handles = []
    if ref is not None:
        handles.append(Line2D([], [], linestyle='--', color='#9A9A9A', linewidth=1.2, label=reference_label))
    handles += [Line2D([], [], marker='o', linestyle='-', markersize=6, color=c, markeredgecolor='black',
                       label=lab) for lab, c in zip(data, OVERLAY_COLORS)]
    fig.suptitle(title, fontsize=16)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.005),
               ncol=len(handles), frameon=False, fontsize=11, columnspacing=2.0)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"'{out_path}' saved")


def plot_topn_panels(path_pattern, top_values, title, out_path, model='XGBoost', metric='roc_auc_ovr',
                     ylabel='Average Score (AUROC)', ylim=(0.6, 0.85), highlight=None,
                     xlabel='Number of Top N Features'):
    """Feature-selection curve: one square panel per ballot, x = number of selected features.

    path_pattern is a scores-parquet path with '{top_n}'. For each N, each dot is one
    repetition's AUROC averaged over the ballot's years; the black-edged circle is the mean
    over repetitions and the line joins those means. Optional dotted vertical line at
    `highlight` (e.g. the N used in the final model).
    """
    rows = []
    for n in top_values:
        s = _load_auc(path_pattern.format(top_n=n), model, metric)
        per_run = s.groupby(['ballot', 'run'])['avg_score'].mean().reset_index()
        rows.append(per_run.assign(top_n=n))
    d_all = pd.concat(rows, ignore_index=True)
    ylim = _extend_ylim(ylim, d_all['avg_score'].min())
    step = min(np.diff(sorted(top_values))) if len(top_values) > 1 else 10

    plt.style.use('seaborn-v0_8-white')
    rng = np.random.default_rng(0)
    n_title_lines = title.count('\n') + 1
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9 + 0.35 * (n_title_lines - 1)), sharey=True)
    for ax, (b, color) in zip(axes, BALLOT_COLORS.items()):
        d = d_all[d_all['ballot'] == b]
        if highlight is not None:
            ax.axvline(highlight, color='#B0B0B0', linestyle=':', linewidth=1.2, zorder=1)
        if not d.empty:
            ax.scatter(d['top_n'] + rng.uniform(-0.12, 0.12, len(d)) * step, d['avg_score'], s=22,
                       color=color, alpha=0.5, edgecolor='none', zorder=2)
            m = d.groupby('top_n')['avg_score'].mean()
            ax.plot(m.index, m.values, color=color, linewidth=1.3, zorder=3)
            ax.scatter(m.index, m.values, s=34, color=color, edgecolor='black', linewidth=0.9, zorder=4)
        ax.set_title(f'Ballot {b.upper()}', fontsize=14, pad=10)
        ax.set_xlim(min(top_values) - step * 0.6, max(top_values) + step * 0.6)
        ax.set_xticks(top_values)
        ax.set_ylim(*ylim)
        ax.set_box_aspect(PANEL_ASPECT)
        ax.grid(False)
        _thin_frame(ax)
    axes[0].set_ylabel(ylabel, fontsize=12)
    axes[1].set_xlabel(xlabel, fontsize=12)
    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"'{out_path}' saved")
