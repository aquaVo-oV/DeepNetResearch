
import numpy as np
from matplotlib import pyplot as plot
from pathlib import Path


model_names = ["infs4", "origs4fixed"]
legend_name = ["replaced-kernel s4", "original s4"]
fig1, ax1 = plot.subplots(figsize=(6, 4))

for model_name, legend_name in zip(model_names, legend_name):
    
    data_path = Path("output") / "20250812123906" / model_name / "eval_result.npy"
    result = np.load(data_path)
    x = np.arange(len(result)) + 1
    y = result
    ax1.plot(x, y, label=legend_name, linestyle='-')

ax1.set_xlabel("Steps")
ax1.set_ylabel("Validation Loss")
ax1.legend(loc="upper left", bbox_to_anchor=(1, 1))
ax1.grid(True, linestyle='--', alpha=0.7)
# EPSとPNG両方のフォーマットで保存
fig1.savefig(Path("output") / "latest" / "figure.eps", format='eps', dpi=300, bbox_inches="tight")
fig1.savefig(Path("output") / "latest" / "figure.png", format='png', dpi=300, bbox_inches="tight")
