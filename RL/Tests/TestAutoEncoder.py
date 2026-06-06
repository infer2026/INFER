import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, ToTensor
from torchvision.datasets import MNIST

from RL.AutoEncoder import AutoEncoder


def main():
    transform     = Compose([ToTensor()])
    train_dataset = MNIST(root="./torch_datasets", train=True, transform=transform, download=True)
    test_dataset = MNIST(root="./torch_datasets", train=False, transform=transform, download=True)

    train_tensor = train_dataset.data.view(-1, 784).to(torch.float32)
    # train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4)
    # test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)

    AutoEncoder.main(train_tensor, 128)


if __name__ == '__main__':
    main()
