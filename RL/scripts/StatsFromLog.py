import glob
import re
from typing import Dict, Optional

import matplotlib.pyplot as plt

from RL.PlotUtils import plot

def _aggregate_score_group(score_group: Dict[str, int]) -> Dict[str, int]:
    scores = [-1.0, 0.0, 1.0, 5.0, 10.0, 20.0, 40.0, 1000000000.0]
    new_score_group = {str(score): 0 for score in scores}
    for score in score_group.keys():
        for i in range(len(scores) - 1):
            if scores[i] <= float(score) < scores[i + 1]:
                new_score_group[str(scores[i])] += score_group[score]
                break
    return new_score_group


def plot_success_count_from_logfile2(log_filepath: str, folder_to_save: Optional[str]) -> None:
    group_size = 1000
    scores_per_group: list[Dict[str, int]] = []    # [{'-1.0': 3, ' 1.0': 2, '10.0': 5}, {}, ...]
    score_group: Dict[str, int] = {}  # {'-1.0': 0, ' 1.0': 0, '10.0': 0}
    f = open(log_filepath, 'r')
    counter = 0
    number_of_groups = 0
    scores_to_ignore = ['0.0']

    score_pattern = re.compile(r"[-+]?\d+\.?\d+")
    for line in f.readlines():
        res = score_pattern.findall(line)
        if len(res) == 0: continue
        score = res[-1]
        score_group.setdefault(score, 0)
        score_group[score] += 1
        counter += 1
        if counter == group_size:
            for score_to_ignore in scores_to_ignore:
                score_group.pop(score_to_ignore)
            counter = 0
            number_of_groups += 1
            scores_per_group.append(score_group)
            score_group ={ key:0 for key in score_group.keys()}
    f.close()

    y_values: Dict[str, list] = {}
    for group in scores_per_group:
        group = _aggregate_score_group(group)
        for score in score_group.keys():
            y_values.setdefault(score, [])
            y_values[score].append(group.get(score, 0))

    y_values = {key:val for key, val in y_values.items() if any(val)}

    x_values = [i * group_size for i in range(number_of_groups)]
    plot(x_values=x_values, y_values=list(y_values.values()), x_label=f'group number',
         y_label=f'count per {group_size} episodes', file_prefix='stats', title='stats',
         legends=list(y_values.keys()), folder_to_save=folder_to_save)

def plot_success_count_from_logfile(log_filepath: str, folder_to_save: Optional[str]) -> None:
    group_size = 1000
    score_per_group = {'-1.0': [], ' 1.0': [], '10.0': []}
    score2name: Dict[str, str] = {'-1.0': 'invalid', ' 1.0': 'valid', '10.0': 'improve'}
    score_group = {'-1.0': 0, ' 1.0': 0, '10.0': 0}
    f = open(log_filepath, 'r')
    counter = 0

    line = f.readline()
    while line:
        for ep_score in score2name.keys():
            if line.rstrip().endswith(ep_score):
                score_group[ep_score] += 1
        counter += 1
        if counter == group_size:
            for key in score_group.keys():
                score_per_group[key].append(score_group[key])
            counter = 0
            score_group = {'-1.0': 0, ' 1.0': 0, '10.0': 0}
        line = f.readline()
    f.close()

    x_values = [i * group_size for i in range(len(score_per_group[list(score_group.keys())[0]]))]
    plot(x_values=x_values, y_values=list(score_per_group.values()), x_label=f'episode',
         y_label=f'count per {group_size} episodes', file_prefix='stats', title='stats',
         legends=[score2name[key] for key in score_group.keys()], folder_to_save=folder_to_save)

def plot_change_of_success_from_logfile(filename: str):
    d = {'-1.0': [], ' 1.0': [], '10.0': []}
    score2name = {'-1.0': 'invalid', ' 1.0': 'valid', '10.0': 'improve'}

    with open(filename, 'r') as f:
        for i, line in enumerate(f.readlines()):
            for key in d:
                d[key].append(1 if line.rstrip().endswith(key) else 0)

    plots = {}
    for key in d:
        l = []
        count = 0
        for was_found in d[key]:
            count += was_found
            l.append(count)
        plots[key] = l

    # normalize success rates to 1
    for key, y_values in plots.items():
        plots[key] = list(map(lambda x: x / y_values[-1], y_values))

    X = list(range(len(list(plots.values())[0])))

    for key, y_values in plots.items():
        plt.plot(X, y_values, label=score2name[key])

    plt.xlabel("Episode")
    plt.ylabel("success rate (normalized to 1)")
    plt.legend()
    plt.show()


def main():
    logfile_path_regex = '/home/name/RL/runs/log_20250625*/*inner*'
    for logfile_path in glob.glob(logfile_path_regex):
        plot_success_count_from_logfile2(logfile_path, None)
    # plot_change_of_success_from_logfile(logfile_path)

if __name__ == '__main__':
    main()