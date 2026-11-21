
from torch.utils.data import Dataset, DataLoader

from training_data import load_training_data
from src.augment import get_augmentation


class SSLDataset(Dataset):
    """Dataset for self-supervised image learning."""

    def __init__(self, data=None, transform=None):
        self.data = data if data is not None else load_training_data()
        self.transform = (
            transform if transform is not None
            else get_augmentation("standard")
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        image = self.data[index]["image"].convert("RGB")

        # Independently augment the same image twice.
        view1 = self.transform(image)
        view2 = self.transform(image)

        # Never pass class labels into SSL training.
        return view1, view2


def create_dataloader(
    batch_size=128,
    mode="standard",
    shuffle=True,
    num_workers=0,
):
    """Create a DataLoader with the selected SSL augmentation."""

    transform = get_augmentation(mode)
    dataset = SSLDataset(transform=transform)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=True,
    )
