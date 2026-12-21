import os
import json
import argparse
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14

def read_final(run_dir):
    """The final-epoch accuracy and the measured size of one run of train_scaling.py (final.json)."""
    path = os.path.join(run_dir, "final.json")
    if not os.path.exists(path):
        raise ValueError(f"missing {path}: run train_scaling.py first (the plot never guesses a value)")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if d.get("final_acc") is None:
        raise ValueError(f"{path} has no final accuracy")
    return d


def load_all_data(full_dataset_name, dist_datasets, base_dir="./results/", configs=None, protocol="hard"):
    """<base_dir>/<series>/<protocol>/<config>/final.json (run_scaling_grid.py layout); the full data is <full_dataset_name>/hard."""
    configs = configs or [f"C{i}" for i in range(1, 9)]
    data = {"full": [], "distilled": {name: [] for name in dist_datasets}, "params": [], "flops": [], "configs": configs}
    for c in configs:
        d = read_final(os.path.join(base_dir, full_dataset_name, "hard", c))
        data["full"].append(d["final_acc"]); data["params"].append(d["n_params"] / 1e6); data["flops"].append(d["flops"] / 1e6)
    for name in dist_datasets:
        for c in configs:
            data["distilled"][name].append(read_final(os.path.join(base_dir, name, protocol, c))["final_acc"])
    return data


def plot_baseline_bubble(acc_list, flops, params):
    """Plot full-data accuracy against FLOPs and highlight the first point."""
    fig, ax = plt.subplots(figsize=(9, 7))

    x = np.array(flops)
    y = np.array(acc_list)
    base_sizes = np.array(params) * 60 

    # Encode parameter count by color and area.
    scatter_bg = ax.scatter(x, y, s=base_sizes, alpha=0.4, c=params, cmap='viridis', 
                            edgecolors='grey', linewidth=1, label='Other Configs')

    c0_x = x[0]
    c0_y = y[0]
    c0_params = params[0]
    c0_size = base_sizes[0] * 1.5 

    ax.scatter(c0_x, c0_y, s=c0_size, color='#D62728', marker='*', 
               edgecolors='gold', linewidth=2.5, zorder=10, label='C0: EfficientNet scale parameter')

    for i in range(len(acc_list)):
        if i == 0:
            ax.annotate(f'C{i} (EfficientNet scale parameter)', (x[i], y[i]),
                        xytext=(10, 10), textcoords='offset points',
                        fontsize=11, fontweight='bold', color='#D62728', zorder=11)
        else:
            ax.annotate(f'C{i}', (x[i], y[i]),
                        xytext=(5, 5), textcoords='offset points', fontsize=9, alpha=0.8)

    cbar = plt.colorbar(scatter_bg)
    cbar.set_label('Parameters (M) - (Bubble Size & Color)')

    ax.legend(loc='lower right', frameon=True, shadow=True)

    ax.set_xlabel('FLOPs (M) (Computational Cost)')
    ax.set_ylabel('Full Dataset Accuracy (%)')
    ax.set_title('Pareto Frontier Analysis: Highlighting the Baseline Configuration')
    ax.grid(True, which='both', linestyle='--', alpha=0.5)
    ax.minorticks_on()

    plt.tight_layout()
    plt.savefig('fig1_baseline_bubble_highlighted.png', dpi=300, bbox_inches='tight')
    print("成功保存: fig1_baseline_bubble_highlighted.png")

def plot_dual_axis_comparison(full_acc, dist_data_dict):
    """Compare full-data and distilled accuracies on separate axes."""
    configs = np.arange(len(full_acc))
    config_labels = [f'C{i + 1}' for i in configs]
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    color1 = '#1f77b4'
    ax1.set_xlabel('Configuration Index')
    ax1.set_ylabel('Full Dataset Accuracy (%)', color=color1)
    line1 = ax1.plot(configs, full_acc, marker='o', color=color1, linewidth=2, label='Full Dataset')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_xticks(configs)
    ax1.set_xticklabels(config_labels)
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Distilled Dataset Accuracy (%)', color='k')
    
    markers = ['s', '^', 'D', 'v', 'p']
    colors = ['#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    lines2 = []
    for idx, (name, acc_list) in enumerate(dist_data_dict.items()):
        marker = markers[idx % len(markers)]
        color = colors[idx % len(colors)]
        line = ax2.plot(configs, acc_list, marker=marker, color=color, linestyle='--', linewidth=1.5, alpha=0.8, label=name)
        lines2.extend(line)
        
    lines = line1 + lines2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', bbox_to_anchor=(0.02, 0.98))
    
    ax1.grid(True, linestyle='--', alpha=0.5)
    plt.title('Accuracy Trend Comparison Across Configurations')
    
    plt.tight_layout()
    plt.savefig('fig2_dual_axis_comparison.png', dpi=300, bbox_inches='tight')
    print("成功保存: fig2_dual_axis_comparison.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot newly generated EfficientNet results.')
    parser.add_argument('--full_dataset', default='full')
    parser.add_argument('--protocol', default='hard', choices=['hard', 'kd'], help='label protocol of the distilled series to plot')
    parser.add_argument('--base_dir', default='./results')
    parser.add_argument('--series', nargs='+', default=["CVDD", "GVBSM", "SCDD", "SRe2L", "WMDD"])
    parser.add_argument('--configs', nargs='+', default=[f"C{i}" for i in range(1, 9)])
    args = parser.parse_args()
    data = load_all_data(args.full_dataset, args.series, base_dir=args.base_dir, configs=args.configs, protocol=args.protocol)
    plot_baseline_bubble(data['full'], data['flops'], data['params'])
    plot_dual_axis_comparison(data['full'], data['distilled'])
