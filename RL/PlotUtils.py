import os
from datetime import datetime
from typing import Optional, Tuple, Union

import matplotlib.pyplot as plt
from os import path


def plot(x_values: list, y_values: Union[list, list[list, ...]],
         x_label: str, y_label: str, file_prefix: str, title: str, folder_to_save: Optional[str] = None,
         legends:  Union[str, list[str]] = None,
         xlim: Optional[Tuple[float, float]] = None, ylim: Optional[Tuple[float, float]] = None,
         linear_scale=True):
    if not isinstance(y_values, list) or len(y_values) == 0:
        return
    fig = plt.figure(figsize=(15, 10))
    if isinstance(y_values, list) and isinstance(y_values[0], list):
        for i, ys in enumerate(y_values):
            plt.plot(x_values, ys, label=legends[i])
    else:
        plt.plot(x_values, y_values, label=y_label)
    if legends is not None:
        plt.legend(legends)
    plt.xlabel(x_label, fontsize=20)
    plt.xticks(fontsize=20, rotation=0)
    plt.ylabel(y_label, fontsize=20)
    plt.yticks(fontsize=20)
    plt.yscale('linear' if linear_scale else 'log')
    plt.title(title, fontsize=20)
    filename = f'{file_prefix}_time={datetime.now().strftime("%d-%m_%H:%M:%S")}'
    if xlim is not None:
        plt.xlim(xlim)
    if ylim is not None:
        plt.ylim(ylim)
    if folder_to_save is not None:
        os.makedirs(folder_to_save, exist_ok=True)
        fig.savefig(path.join(folder_to_save, filename)+'.png')
    plt.show()
