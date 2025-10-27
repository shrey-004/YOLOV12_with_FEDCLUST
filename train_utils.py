import torch
from tqdm import tqdm

def compute_loss(preds, labels):
    """
    A simplified dummy loss for demonstration.
    A real YOLO loss is much more complex (box, objectness, class losses).
    This version handles the list of prediction tensors from the model.
    """
    total_loss = 0.0
    # The model returns predictions at 3 different scales
    if isinstance(preds, list):
        # A simple approach: calculate a dummy loss for each output and sum them
        for pred in preds:
            # A simple regression target: try to make the mean prediction 0.5
            total_loss += torch.nn.functional.mse_loss(pred.mean(), torch.tensor(0.5))
    else:
        # Fallback for simpler models
        total_loss = torch.nn.functional.mse_loss(preds.mean(), torch.tensor(0.5))
        
    return total_loss

def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    for imgs, labels in tqdm(dataloader, desc=f"Training"):
        imgs = imgs.to(device)
        # labels are not used in dummy loss, but kept for correct structure
        
        optimizer.zero_grad()
        preds = model(imgs)
        loss = compute_loss(preds, labels)
        
        if loss is not None:
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
    return total_loss / len(dataloader)

def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for imgs, labels in tqdm(dataloader, desc="Validating"):
            imgs = imgs.to(device)
            preds = model(imgs)
            loss = compute_loss(preds, labels)

            if loss is not None:
                total_loss += loss.item()

    return total_loss / len(dataloader)