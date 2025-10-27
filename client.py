import flwr as fl
import torch
from torch.utils.data import DataLoader
from yolo_model import YOLOv5 # Corrected model import
from dataset_utils import YOLODataset, yolo_collate_fn
from train_utils import train_one_epoch, evaluate
import os

# --- Configuration ---
CLIENT_ID = int(os.environ.get("CLIENT_ID", 1))
DEVICE = "cpu"  # Force CPU as requested
DATA_PATH = f"Federated_COCO128/client_{CLIENT_ID}/"
EPOCHS = 1 # Keep epochs low for faster rounds
BATCH_SIZE = 4 # Adjust batch size for CPU

# --- Model & Data ---
print(f"Client {CLIENT_ID}: Loading model and data...")
model = YOLOv5(num_classes=80).to(DEVICE)

# Note: Ensure your data paths are correct.
train_dataset = YOLODataset(
    os.path.join(DATA_PATH, "data.yaml"),
    os.path.join(DATA_PATH, "images/train"),
    os.path.join(DATA_PATH, "labels/train")
)
val_dataset = YOLODataset(
    os.path.join(DATA_PATH, "data.yaml"),
    os.path.join(DATA_PATH, "images/val"),
    os.path.join(DATA_PATH, "labels/val")
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=yolo_collate_fn)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=yolo_collate_fn)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# --- Flower Client ---
class YOLOClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        print(f"Client {CLIENT_ID}: Sending parameters to server.")
        return [val.cpu().numpy() for _, val in model.state_dict().items()]

    def set_parameters(self, parameters):
        print(f"Client {CLIENT_ID}: Receiving parameters from server.")
        state_dict = dict(zip(model.state_dict().keys(), [torch.tensor(p) for p in parameters]))
        model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        print(f"Client {CLIENT_ID}: Starting training...")
        self.set_parameters(parameters)
        for _ in range(EPOCHS):
            train_one_epoch(model, train_loader, optimizer, DEVICE)
        return self.get_parameters(config), len(train_loader.dataset), {}

    def evaluate(self, parameters, config):
        print(f"Client {CLIENT_ID}: Starting evaluation...")
        self.set_parameters(parameters)
        loss = evaluate(model, val_loader, DEVICE)
        return float(loss), len(val_loader.dataset), {"loss": float(loss)}

# --- Start Client ---
print(f"Client {CLIENT_ID} is ready.")
fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=YOLOClient())