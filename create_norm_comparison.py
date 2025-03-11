import matplotlib.pyplot as plot
import numpy as np
from pathlib import Path

# フォントサイズの設定
plot.rcParams['font.size'] = 18  # 基本のフォントサイズ
plot.rcParams['axes.labelsize'] = 20  # 軸ラベルのフォントサイズ
plot.rcParams['axes.titlesize'] = 20  # タイトルのフォントサイズ
plot.rcParams['xtick.labelsize'] = 18  # x軸目盛りのフォントサイズ
plot.rcParams['ytick.labelsize'] = 18  # y軸目盛りのフォントサイズ
plot.rcParams['legend.fontsize'] = 18  # 凡例のフォントサイズ

def arrange(x):
    return x

def create_latex_table(final_values):
    """Create a LaTeX table from the final values"""
    latex_str = "\\begin{table}[htbp]\n"
    latex_str += "\\centering\n"
    latex_str += "\\caption{Comparison of Different Norm Values}\n"
    latex_str += "\\begin{tabular}{|l|r|r|r|}\n"
    latex_str += "\\hline\n"
    latex_str += "Norm & Metric0 & Train Loss & Eval Loss \\\\\n"
    latex_str += "\\hline\n"
    
    # Add data rows
    for norm in final_values:
        latex_str += f"{norm} & {final_values[norm]['metric0']:.4f} & {final_values[norm]['train']:.4f} & {final_values[norm]['eval']:.4f} \\\\\n"
    
    latex_str += "\\hline\n"
    latex_str += "\\end{tabular}\n"
    latex_str += "\\label{tab:norm_comparison}\n"
    latex_str += "\\end{table}"
    
    return latex_str

def create_norm_comparison():
    # ディレクトリ名のリスト
    norm_dirs = ["norm2", "norm8", "norm32", "norm128", "norm512"]
    
    # 最終値を格納する辞書
    final_values = {}
    
    # metric0のグラフ
    fig1, ax1 = plot.subplots(figsize=(12, 8))
    
    for norm_dir in norm_dirs:
        data_path = Path("output") / "latest" / norm_dir / "metric0.npy"
        result = np.load(data_path)
        x = np.arange(len(result))
        y = arrange(result)
        ax1.plot(x, y, label=f"norm={norm_dir[4:]}", alpha=0.7)
        
        # 最終値を保存
        norm_key = f"norm={norm_dir[4:]}"
        if norm_key not in final_values:
            final_values[norm_key] = {}
        final_values[norm_key]['metric0'] = y[-1]
    
    # originalのデータを最後に追加して一番上に表示
    data_path = Path("output") / "latest" / "original" / "metric0.npy"
    result = np.load(data_path)
    x = np.arange(len(result))
    y = arrange(result)
    ax1.plot(x, y, label="original", linestyle='--', color='red', linewidth=2.5, zorder=10)
    final_values['original'] = {'metric0': y[-1]}
    
    ax1.set_xlabel("Steps")
    ax1.set_ylabel("Metric Value")
    ax1.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # EPSとPNG両方のフォーマットで保存
    fig1.savefig(Path("output") / "latest" / "norm_comparison_metric0.eps", format='eps', dpi=300, bbox_inches="tight")
    fig1.savefig(Path("output") / "latest" / "norm_comparison_metric0.png", format='png', dpi=300, bbox_inches="tight")
    
    # train_lossのグラフ
    fig2, ax2 = plot.subplots(figsize=(10, 6))
    
    for norm_dir in norm_dirs:
        data_path = Path("output") / "latest" / norm_dir / "train_result.npy"
        result = np.load(data_path)
        x = np.arange(len(result))
        y = arrange(result)
        ax2.plot(x, y, label=f"norm={norm_dir[4:]}", alpha=0.7)
        final_values[f"norm={norm_dir[4:]}"]['train'] = y[-1]
    
    # originalのデータを最後に追加して一番上に表示
    data_path = Path("output") / "latest" / "original" / "train_result.npy"
    result = np.load(data_path)
    x = np.arange(len(result))
    y = arrange(result)
    ax2.plot(x, y, label="original", linestyle='--', color='red', linewidth=2.5, zorder=10)
    final_values['original']['train'] = y[-1]
    
    ax2.set_xlabel("Steps")
    ax2.set_ylabel("Loss")
    ax2.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.set_yscale('log')  # 損失は対数スケールで表示
    
    # EPSとPNG両方のフォーマットで保存
    fig2.savefig(Path("output") / "latest" / "norm_comparison_train_loss.eps", format='eps', dpi=300, bbox_inches="tight")
    fig2.savefig(Path("output") / "latest" / "norm_comparison_train_loss.png", format='png', dpi=300, bbox_inches="tight")

    # eval_lossのグラフ
    fig3, ax3 = plot.subplots(figsize=(10, 6))
    
    for norm_dir in norm_dirs:
        data_path = Path("output") / "latest" / norm_dir / "eval_result.npy"
        result = np.load(data_path)
        x = np.arange(len(result))
        y = arrange(result)
        ax3.plot(x, y, label=f"norm={norm_dir[4:]}", alpha=0.7)
        final_values[f"norm={norm_dir[4:]}"]['eval'] = y[-1]
    
    # originalのデータを最後に追加して一番上に表示
    data_path = Path("output") / "latest" / "original" / "eval_result.npy"
    result = np.load(data_path)
    x = np.arange(len(result))
    y = arrange(result)
    ax3.plot(x, y, label="original", linestyle='--', color='red', zorder=10)
    final_values['original']['eval'] = y[-1]
    
    ax3.set_xlabel("Steps")
    ax3.set_ylabel("Loss")
    ax3.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax3.grid(True, linestyle='--', alpha=0.7)
    ax3.set_yscale('log')  # 損失は対数スケールで表示
    
    # EPSとPNG両方のフォーマットで保存
    fig3.savefig(Path("output") / "latest" / "norm_comparison_eval_loss.eps", format='eps', dpi=300, bbox_inches="tight")
    fig3.savefig(Path("output") / "latest" / "norm_comparison_eval_loss.png", format='png', dpi=300, bbox_inches="tight")

    # Create and save LaTeX table
    latex_table = create_latex_table(final_values)
    with open(Path("output") / "latest" / "norm_comparison_table.tex", "w") as f:
        f.write(latex_table)

if __name__ == "__main__":
    create_norm_comparison()