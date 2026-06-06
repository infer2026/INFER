import numpy as np

from RL.PlotUtils import plot


def func(progress_remaining: float, end_fraction: float, end: float, start: float) -> float:
    if (1 - progress_remaining) > end_fraction:
        return end
    else:
        return start + (1 - progress_remaining) * (end - start) / end_fraction


def main():
    progress = np.arange(1,0,-0.01)
    for end_fraction in [1 ,0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]:
        exploration_rate = [func(p, end_fraction, 0.01, 1.0 )
                            for p in progress]
        plot(progress, exploration_rate, "progress", "exploration_rate",
             file_prefix="", title="StableBaseline exploration scheduler for specific end_fraction")

if __name__ == '__main__':
    main()