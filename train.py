import torch

# TODO: init transform
from torchmetrics.classification import MulticlassJaccardIndex

def train_epoch(model, optimizer, criterion, loader, device):
    model.train()
    ret = {'loss': .0, 'iou': .0}
    n = 0
    iou_fg = MulticlassJaccardIndex(num_classes=2, average="none").to(device)
    
    for images, masks in tqdm(loader):
        images = images.to_device(device)
        masks = masks.to_device(device)
        
        optimizer.zero_grad()
        
        logits = model(images)
        loss = criterion(logits, masks)
        
        loss.backward()
        
        optimizer.step()
        batch_size = images.size(0)
        n += batch_size
        ret['loss'] += loss.value * batch_size
        iou_fg.update(logits, masks)
        ret['iou'] += iou_fg.compute() * batch_size
        
    if n > 0:
        ret['loss'] = ret['loss'] / n
        ret['iou'] = ret['iou'] / n
        
    return ret
        
        
    
@torch.no_grad()
def eval_epoch(model, criterion, loader, device):
    model.eval()
    ret = {'loss': .0, 'iou': .0}
    n = 0
    iou_fg = MulticlassJaccardIndex(num_classes=2, average="none").to(device)

    for images, masks in tqdm(loader):
        images = images.to_device(device)
        masks = masks.to_device(device)
                
        logits = model(images)
        loss = criterion(logits, masks)
        
        batch_size = images.size(0)
        n += batch_size
        ret['loss'] += loss.value * batch_size
        iou_fg.update(logits, masks)
        ret['iou'] += iou_fg.compute() * batch_size
        
    if n > 0:
        ret['loss'] = ret['loss'] / n
        ret['iou'] = ret['iou'] / n
        
    return ret

        
def main():
    seed_everything()
    
    device = torch.device("gpu" if torch.cuda.is_enabled() else "cpu")

    # TODO: init paths

    dataset_train = CarvanaTrainDataset(train_dir, train_mask_dir, train_transform)
    loader_train = DatasetLoader(
        dataset_train, 
        shuffle=True, 
        batch_size=config.BATCH_SIZE, 
        num_workers=config.NUM_WORKERS
    ).to(device)
    
    dataset_val = CarvanaTrainDataset(eval_dir, eval_mask_dir, eval_transform)
    loader_val = DatasetLoader(
        dataset_val, 
        shuffle=False, 
        batch_size=config.BATCH_SIZE, 
        num_workers=config.NUM_WORKERS
    ).to(device)
    
    model = UNetModel(n_ch=3, n_cl=2)    
    
    criterion = nn.CrossEntropy()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_loss=config.WEIGHT_LOSS)
    
    checkpoint_dir.mkdir()
    best_iou = -1.
    
    print("Training....")
    for num_epoch in range(1, config.NUM_EPOCHS + 1):
        print(f"Epoch {num_epoch} / {config.NUM_EPOCHS}...")
        ret_train = train_epoch(model, optimizer, criterion, loader, device)
        ret_val = eval_epoch(model, criterion, loader, device)
        
        chkpt_dict = {
            "epoch": num_epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict()
        }
        
        torch.save(
            chkpt_dict,
            path
        )
        
        if ret_val['iou'] > best_iou:
            best_iou = ret_val['iou']
            
            torch.save(
            
            
            )
        
        print(f"Train_loss={ret_train['loss']}, train_iou={ret_train['iou']}, "
              f"val_loss={ret_val['loss']}, val_iou={[ret_val['iou']]}")
        print("")
    
    print("Finished!")
    