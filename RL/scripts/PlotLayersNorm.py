import re
import matplotlib.pyplot as plt

def main():
    # Read the log file
    log_file = "../jobs_outputs/job-1785003.out"  # Replace with your log file name
    with open(log_file, "r") as file:
        log_data = file.readlines()

    # Parse the log data
    gradient_data = {}
    epoch_pattern = r"Epoch (\d+), Layer: (\w+\.\w+), Gradient Norm: ([\d.eE+-]+)"
    for line in log_data:
        match = re.search(epoch_pattern, line)
        if match:
            epoch = int(match.group(1))
            layer = match.group(2)
            grad_norm = float(match.group(3))
            if layer not in gradient_data:
                gradient_data[layer] = []
            gradient_data[layer].append((epoch, grad_norm))

    # Plot the gradient norms
    plt.figure(figsize=(12, 6))
    for layer, values in gradient_data.items():
        epochs, norms = zip(*values)
        plt.plot(epochs, norms, label=layer)

    plt.xlabel("Epoch")
    plt.ylabel("Gradient Norm")
    plt.yscale('log')
    plt.title("Gradient Norms for Each Layer Across Epochs")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    main()