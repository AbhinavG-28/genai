import os
import scipy.io
import cv2
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms


class StanfordCarsDataset(Dataset):
    def __init__(self, img_dir, annos_path, meta_path, transform=None):
        self.transform = transform

        meta = scipy.io.loadmat(meta_path)
        self.classes = [c[0] for c in meta['class_names'][0]]

        annos = scipy.io.loadmat(annos_path)['annotations'][0]
        self.samples = []

        for a in annos:
            fname = None
            label = None

            # Try structured format
            if hasattr(a, "dtype") and a.dtype.names is not None:
                for field in a.dtype.names:
                    key = field.lower()
                    if "fname" in key:
                        fname = str(a[field][0])
                    if "class" in key:
                        label = int(a[field][0][0]) - 1

            # Fallback safe parsing
            if fname is None or label is None:
                for item in a:
                    try:
                        val = str(item[0]) if hasattr(item, "__getitem__") else str(item)

                        if ".jpg" in val:
                            fname = val

                        if hasattr(item, "__len__"):
                            num = int(item[0])
                            if 0 < num < 300:
                                label = num - 1
                    except:
                        continue

            if fname is None or label is None:
                continue  # skip bad entries safely

            self.samples.append((os.path.join(img_dir, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        image = cv2.imread(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image)

        return image, label


# ---------------- TRANSFORMS ----------------
def get_transforms(img_size=224):
    train_tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.4),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    return train_tf, val_tf


# ---------------- DATALOADERS ----------------
def get_dataloaders(data_dir="./data", batch_size=32, img_size=224):
    train_tf, val_tf = get_transforms(img_size)

    train_img = os.path.join(data_dir, "cars_train", "cars_train")
    train_ann = os.path.join(data_dir, "car_devkit", "devkit", "cars_train_annos.mat")
    meta      = os.path.join(data_dir, "car_devkit", "devkit", "cars_meta.mat")

    full_train = StanfordCarsDataset(train_img, train_ann, meta, train_tf)

    val_size = int(0.1 * len(full_train))
    train_size = len(full_train) - val_size

    train_ds, val_ds = random_split(full_train, [train_size, val_size])
    val_ds.dataset.transform = val_tf

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True
    )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )

    return train_loader, val_loader, None, len(full_train.classes)