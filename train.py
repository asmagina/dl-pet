from __future__ import annotations

import config
from model import UNetModel
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint  # for gradient checkpointing
from PIL import Image

from dataloader import CarvanaTrainDataset
from torch.utils.data import DataLoader

from lightning.pytorch import seed_everything

import albumentations as A

from pathlib import Path

train_transform = A.Compose([
    A.Resize(config.IMAGE_SIZE[0], config.IMAGE_SIZE[1]),
    A.Rotate(),
    A.HorizontalFlip(),
    A.Normalize(),
    A.ToTensorV2()
])

eval_transform = A.Compose([
    A.Resize(config.IMAGE_SIZE[0], config.IMAGE_SIZE[1]),
    A.Normalize(),
    A.ToTensorV2(),
    ]) 
  
def calc_metric(pred, target) -> float:
    # TODO: complete
    return .0

def train_step(model, images, optimizer, citerion):
    model.train()
    optimizer.zero_grad() 
    logits = model(image)
    loss = criterion(pred_masks, mask)
    loss.backwards()
    optimizer.step()
    return loss.item(), logits
    
    
def train_epoch(
    model: nn.Module, 
    loader : ImageFolder, 
    criterion, optimizer, device
) -> dict[str, float]:
    metric_sum = .0
    loss_sum = .0
    n = 0
    
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        batch_n = images.size(0)
        
        optimizer.zero_grad() 
        logits = model(images)
        
        loss = criterion(logits, targets)
        loss.backward()
        
        optimizer.step()
        
        metric = calc_metric(logits.argmax(dim=1), targets)
        metric_sum += metric + batch_n
        
        loss_sum += loss.item() * batch_n
        n += batch_n
    
    return {'loss': loss_sum / n, 'iou': metric_sum / n}

@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.train()
    metric_sum = .0
    loss_sum = .0
    n = 0    

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        batch_n = images.size(0)
        
        logits = model(images)
        
        loss = criterion(pred_masks, mask)
                    
        metric = calc_metric(logits.argmax(dim=1), pred)
        metric_sum += metric + batch_n
        
        loss_sum += loss.item() * batch_n
        n += batch_n
    
    return {'loss' : loss_sum / n, 'metric': metric_sum / n }

def main():
    seed_everything(config.SEED, workers=True)
        
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_dir = Path(config.DATATASET_DIR) / "train"
    train_mask_dir = Path(config.DATATASET_DIR)  / "train_masks"
    
    val_dir = Path(config.DATATASET_DIR) / "val"
    val_mask_dir = Path(config.DATATASET_DIR) / "val_masks"
    
    ckpt_dir = Path(config.CHECKPOINT_DIR)
        
    dataset_train = CarvanaTrainDataset(train_dir, train_mask_dir, transform=train_transform)
    loader_train = DataLoader(dataset_train, shuffle=True, batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS)
    
    dataset_val = CarvanaTrainDataset(val_dir, val_mask_dir, transform=eval_transform)
    loader_val = DataLoader(dataset_val, shuffle=False, batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS)
    
    model = UNetModel(num_channels=3, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LR,
        weight_decay=config.WEIGHT_DECAY
    )
    
       
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.NUM_EPOCHS,
        eta_min=config.LR_MIN
    )
    
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    best_metric = -1.0
    
    for epoch in range(1, config.NUM_EPOCHS + 1):
        train_metrics = train_epoch(model, loader_train, criterion, optimizer, device)
        val_metrics = eval_epoch(model, loader_val, criterion, device)
        scheduler.step()
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict()
            },
            checkpoint_dir / "last.pt"
        )
    
        if best_metric < val_metrics['iou']:
            best_metric = val_metrics['metrics']
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict()                
                },
                checkpoint_dir / "best.pt",
            )
        break

if __name__ == "__main__":
    # images = torch.randn(2, 3, 64, 64)   # B, RGB, H, W
    # masks  = torch.randint(0, 2, (2, 64, 64))  # B, H, W, классы 0/1
    
    # device = torch.device("cpu")
    # model = UNetModel(num_channels=3, num_classes=2).to(device)
    # model.eval()
    # with torch.no_grad():
    #     logits = model(images)
    # print(logits.shape)
    main()
    