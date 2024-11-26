
eval_name = "metric0.npy"
plot_range = [0.95, 1]

from fileinput import filename
import matplotlib.pyplot as plot
import numpy as np
from pathlib import Path


def arrange(x):
    return x

def creategraphs(
    namelist:list,
    titles:list,
    filename:str,
    out_names: list,
    plot_range:list,
    labels: list = None,
    label = None,
    colorslist:list = None,
    prevcount:int = 0
    ):
    
    if colorslist == None:
        colorslist = [
            [None for _ in name]
            for name in namelist
        ]
        
    assert(label is not None or labels is not None)
    if label is not None:
        labels = [label for _ in namelist]
        
    for dir_names, title, out_name, label, colors in zip(namelist, titles, out_names,labels, colorslist):
        if prevcount == 0:            
            eval_results = (
                np.load(Path("output") / d_name / "latest" / filename) 
                for d_name in dir_names
                )
        else :
            prevpath = Path("previous/"*prevcount)
            eval_results = (
                np.load(Path("output") / d_name / "latest" / prevpath / filename) 
                for d_name in dir_names
                )
            
        
        fig, ax = plot.subplots()

        for result, l, c in zip(eval_results, label, colors):
            x = np.arange(len(result))    
            y = arrange(result)
            ax.plot(x, y, label=l, color=c)
        
        ax.set_title(title)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        ax.set_ylim(plot_range)
        # ax.set_yscale('log') 
        # ax.set_xscale('log') 
        
        fig.savefig(Path("output") / out_name, dpi=300, bbox_inches= "tight") 
        
namelist = [
    [
        "sm_dx00625_kai1_fixed",
        "sm_dx00625_kai2_fixed",
        "sm_dx00625_kai3_fixed",
        "sm_dx00625_kai4_fixed",
    ],[
        "sm_dx0125_kai1_fixed",
        "sm_dx0125_kai2_fixed",
        "sm_dx0125_kai3_fixed",
        "sm_dx0125_kai4_fixed",
    ],[
        "sm_dx025_kai1_fixed",
        "sm_dx025_kai2_fixed",
        "sm_dx025_kai3_fixed",
        "sm_dx025_kai4_fixed",
    ],[
        "sm_dx05_kai1_fixed",
        "sm_dx05_kai2_fixed",
        "sm_dx05_kai3_fixed",
        "sm_dx05_kai4_fixed",
    ],[
        "sm_dx1_kai1_fixed",
        "sm_dx1_kai2_fixed",
        "sm_dx1_kai3_fixed",
        "sm_dx1_kai4_fixed",
    ],[
        "sm_dx2_kai1_fixed",
        "sm_dx2_kai2_fixed",
        "sm_dx2_kai3_fixed",
        "sm_dx2_kai4_fixed",
    ],[
        "sm_dx4_kai1_fixed",
        "sm_dx4_kai2_fixed",
        "sm_dx4_kai3_fixed",
        "sm_dx4_kai4_fixed",
    ],
]

titles = [
    "dx=0.6125",
    "dx=0.125",
    "dx=0.25",
    "dx=0.5",
    "dx=1",
    "dx=2",
    "dx=4",
]

out_names = [
    "dx06125",
    "dx0125",
    "dx025",
    "dx05",
    "dx1",
    "dx2",
    "dx4",
]

label = [
    "l=1",
    "l=2",
    "l=3",
    "l=4",
]

creategraphs(
    namelist= namelist,
    titles= titles,
    out_names= out_names,
    label= label,
    filename= eval_name,
    plot_range= plot_range
)
        
        
namelist = [
    [
    "sm_dx00625_kai1_fixed",
    "sm_dx0125_kai1_fixed",
    "sm_dx025_kai1_fixed",
    "sm_dx05_kai1_fixed",
    "sm_dx1_kai1_fixed",
    "sm_dx2_kai1_fixed",
    "sm_dx4_kai1_fixed",
    ],[
    "sm_dx00625_kai2_fixed",
    "sm_dx0125_kai2_fixed",
    "sm_dx025_kai2_fixed",
    "sm_dx05_kai2_fixed",
    "sm_dx1_kai2_fixed",
    "sm_dx2_kai2_fixed",
    "sm_dx4_kai2_fixed",
    ],[
    "sm_dx00625_kai3_fixed",
    "sm_dx0125_kai3_fixed",
    "sm_dx025_kai3_fixed",
    "sm_dx05_kai3_fixed",
    "sm_dx1_kai3_fixed",
    "sm_dx2_kai3_fixed",
    "sm_dx4_kai3_fixed",
    ],[
    "sm_dx00625_kai4_fixed",
    "sm_dx0125_kai4_fixed",
    "sm_dx025_kai4_fixed",
    "sm_dx05_kai4_fixed",
    "sm_dx1_kai4_fixed",
    "sm_dx2_kai4_fixed",
    "sm_dx4_kai4_fixed",
    ]
]

label = [
    "dx=0.0625",
    "dx=0.125",
    "dx=0.25",
    "dx=0.5",
    "dx=1",
    "dx=2",
    "dx=4"
]

filenames = [
    "dx06125",
    "dx0125",
    "dx025",
    "dx05",
    "dx1",
    "dx2",
    "dx4",
]

titles = [
    "l=1",
    "l=2",
    "l=3",
    "l=4",
]

out_names = [
    "kai1",
    "kai2",
    "kai3",
    "kai4",
]


creategraphs(
    namelist= namelist,
    label= label,
    titles= titles,
    out_names= out_names,
    filename= eval_name,
    plot_range= plot_range
)
        
        

dir_names = [
    "sm_dx00625_kai1_fixed",
    "sm_dx0125_kai1_fixed",
    "sm_dx025_kai1_fixed",
    "sm_dx05_kai1_fixed",
    "sm_dx1_kai1_fixed",
    "sm_dx2_kai1_fixed",
    "sm_dx4_kai1_fixed",
    
    "sm_dx00625_kai2_fixed",
    "sm_dx0125_kai2_fixed",
    "sm_dx025_kai2_fixed",
    "sm_dx05_kai2_fixed",
    "sm_dx2_kai2_fixed",
    "sm_dx4_kai2_fixed",
    
    "sm_dx00625_kai3_fixed",
    "sm_dx0125_kai3_fixed",
    "sm_dx025_kai3_fixed",
    "sm_dx05_kai3_fixed",
    "sm_dx1_kai3_fixed",
    "sm_dx2_kai3_fixed",
    "sm_dx4_kai3_fixed",
    
    "sm_dx00625_kai4_fixed",
    "sm_dx0125_kai4_fixed",
    "sm_dx025_kai4_fixed",
    "sm_dx05_kai4_fixed",
    "sm_dx1_kai4_fixed",
    "sm_dx2_kai4_fixed",
    "sm_dx4_kai4_fixed",
    
    
    "sm_dx1_kai2_fixed",
]


label = [
    "dx=0.0625, l=1",
    "dx=0.125, l=1",
    "dx=0.25, l=1",
    "dx=0.5, l=1",
    "dx=1, l=1",
    "dx=2, l=1",
    "dx=4, l=1",
    
    "dx=0.0625, l=2",
    "dx=0.125, l=2",
    "dx=0.25, l=2",
    "dx=0.5, l=2",
    "dx=2, l=2",
    "dx=4, l=2",
    
    "dx=0.0625, l=3",
    "dx=0.125, l=3",
    "dx=0.25, l=3",
    "dx=0.5, l=3",
    "dx=1, l=3",
    "dx=2, l=3",
    "dx=4, l=3",
    
    "dx=0.0625, l=4",
    "dx=0.125, l=4",
    "dx=0.25, l=4",
    "dx=0.5, l=4",
    "dx=1, l=4",
    "dx=2, l=4",
    "dx=4, l=4",
    
    "dx=1, l=2 (original hippo)",
]

colors = [
    "#F6AA00",
    "#F6AA00",
    "#F6AA00",
    "#F6AA00",
    "#F6AA00",
    "#F6AA00",
    "#F6AA00",
    
    "#4DC4FF",
    "#4DC4FF",    
    "#4DC4FF",
    "#4DC4FF",
    "#4DC4FF",
    "#4DC4FF",
    
    "#03AF7A",
    "#03AF7A",
    "#03AF7A",
    "#03AF7A",
    "#03AF7A",
    "#03AF7A",
    "#03AF7A",
    
    "#d8b2ff",
    "#d8b2ff",    
    "#d8b2ff",
    "#d8b2ff",
    "#d8b2ff",
    "#d8b2ff",
    "#d8b2ff",
    
    "#000000",
]

        
creategraphs(
    namelist= [
        dir_names
    ],
    label = label,
    titles=[
        "full"
    ],
    out_names= [
        "full"
    ],
    colorslist= [
        colors
    ],
    filename = eval_name,
    plot_range= plot_range,
)

