import torch
from torch.utils.data import Dataset
from pathlib import Path

class socialNavDataset(Dataset):
    def __init__(self, files):
        if not files:
            raise ValueError ("No files")
        recordinigns = []
        for path in files:
            recording = torch.load(path, map_location="cpu", weights_only=True)
            recordinigns.append(recording)

        self.data = {name: torch.cat([recording[name] for recording in recordinigns]) for name in recordinigns[0]}


    
    def __len__(self):
        return len(self.data["z_past"])

    def __getitem__(self, idx):

        return {name: tensor[idx] for name, tensor in self.data.items()}

def group_sessions(site_dir):
    site_dir = Path(site_dir)
    site = site_dir.name
    groups = {}

    for path in sorted(site_dir.glob("*.pt")):
        if site == "cmu":
            if "_ros2bag_" not in path.stem:
                raise ValueError(f"Unexpected CMU filename {path.name}")

            session = path.stem.split("_ros2bag_", 1)[0]
        if site == "gmu":
            if "_merged_" not in path.stem:
                raise ValueError(f"Unexpected GMU filename {path.name}")
            reodrding = path.stem.split("_merged_", 1)[0]
            session, segment = reodrding.rsplit("_",1)
            if not segment.isdigit():
                raise ValueError(f"unexpedcted GMU segment: {path.name}")

        session_id = f"{site}/{session}"
        groups.setdefault(session_id, []).append(path)
    return groups

def train_test_split(session, seed=40):
    processed_root = Path(session)
    splits= {"train": [], "val": [], "test": []}
    generator = torch.Generator().manual_seed(seed)

    for site in ("cmu", "gmu"):
        groups = group_sessions(processed_root / site)
        sessions = sorted(groups)
        if len(sessions) <3:
            raise ValueError(f"Need at least 3 sessions for {site}")
        n_val = round(len(sessions) * .1)
        n_test = round(len(sessions) *.1)
        n_train = len(sessions) - n_test - n_val
        session_splits = torch.utils.data.random_split(sessions, [n_train, n_val, n_test], generator=generator)

        for split_name, selected_session in zip(splits, session_splits):
            for session in selected_session:
                splits[split_name].extend(groups[session])


    return splits



# if __name__ == "__main__":
    # data = [1, 2, 3, 4, 5]
    # import random
    # z_past = [random.randint(0, 10) for _ in range(5)]
    # z_future = [random.randint(0, 10) for _ in range(5)]
    # poses = [random.randint(0, 10) for _ in range(5)]
    # boxes = [random.randint(0, 10) for _ in range(5)]
    # mask = [random.randint(0, 10) for _ in range(5)]
    # dataset = socialNavDataset(data, z_past, z_future, poses, boxes, mask)
    # loader = torch.utils.data.DataLoader(dataset, batch_size=2)
    # print(len(dataset))
    # print(dataset[0])
    # for batch in loader:
    #     print(batch)
    # data = torch.load("data/try.pt", weights_only=True)

    # dataset = socialNavDataset(
    #     data,
    #     data["z_past"],
    #     data["z_future"],
    #     data["poses"],
    #     data["boxes"],
    #     data["mask"]
    # )

    # loader = torch.utils.data.DataLoader(
    #     dataset,
    #     batch_size=2,
    #     shuffle=True
    # )

    # print("Number of samples:", len(dataset))

    # for batch in loader:
    #     print("Past:", batch["z_past"].shape)
    #     print("Future:", batch["z_future"].shape)
    #     print("Poses:", batch["poses"].shape)
    #     print("Boxes:", batch["boxes"].shape)
    #     print("Mask:", batch["mask"].shape)
    