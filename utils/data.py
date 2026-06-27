import cv2
import random
import os
import torch
import math

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class MRIDataset(Dataset):
    def __init__(
        self, IMAGES_DIR, SUBSET, VALIDATION_SIZE=0.3, IMAGE_SIZE=224, SEED=111
    ):
        """
        The dataset contains brain MRI images categorized into a stroke type or normal.
        There are three categories: Haemorrhagic, Ischemic and normal.

        Dataset publicly available on Kaggle:
        https://www.kaggle.com/datasets/mitangshu11/brain-stroke-mri-images
        """
        random.seed(SEED)
        self.IMAGE_SIZE = IMAGE_SIZE
        self.cls_indices = {
            "Normal": 0,
            "Haemorrhagic": 1,
            "Ischemic": 2,
        }

        volumes = {}
        labels = {}

        for dirpath, _, filenames in os.walk(IMAGES_DIR):
            images = []

            # category from subdirectory name
            cls = dirpath.split("/")[-1]
            if cls == "Strok_CLF":
                continue

            # retrieve images
            for filename in sorted(
                filter(lambda f: ".png" in f, filenames),
                key=lambda f: f.split(".")[0].split("-")[0],
            ):
                filepath = os.path.join(dirpath, filename)
                image = cv2.imread(filepath, flags=cv2.IMREAD_GRAYSCALE)
                images.append(image)

            # split data
            k = math.ceil(len(images) * VALIDATION_SIZE)
            n = len(images)
            subset_indices = [i for i in random.sample(range(n), k)]

            if SUBSET == "train":
                subset_indices = set(range(n)).difference(subset_indices)

            images = [images[i] for i in subset_indices]

            # store images
            volumes[cls] = images

            # store labels (0 - Normal, 1 - Haemorrhagic, 2 - Ischemic)
            labels[cls] = torch.full((len(images),), len(volumes) - 1)

        self.volumes = volumes
        self.labels = labels

        self.data_pair = [
            (image, label)
            for cls in volumes.keys()
            for (image, label) in zip(volumes[cls], labels[cls])
        ]
        random.shuffle(self.data_pair)

    def __len__(self):
        return len(self.data_pair)

    def __getitem__(self, index):
        image, label = self.data_pair[index]

        transform_list = [
            transforms.ToTensor(),
            transforms.Resize((self.IMAGE_SIZE, self.IMAGE_SIZE)),
        ]
        transform = transforms.Compose(transform_list)
        image = transform(image)

        return image, label
