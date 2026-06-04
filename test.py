
class CarvanaTestDataset(Dataset):
    def __init__(self, root, transform):
        self.names = Path(root).glob("*.jpg")
        self.transform = transform
        
    def __getiten__(self, idx):
        name = self.names[idx]
        image = io.imread(name)
        out = self.transform(image)
        
        return name, out
    

ransform_eval = A.Compose(
    [
        A.Normalize(),
        A.Resize(),
        A.ToTensorV2()
    ]
)

def main():
    seed_everything()
    
    device = torch.device("cuda" if torch.cuda.is_enabled() else "cpu")

    # TODO: init paths

    dataset_test = CarvanaTestDataset(test_dir, eval_transform)
    loader_train = DatasetLoader(
        dataset_train, 
        shuffle=False, 
        batch_size=config.BATCH_SIZE, 
        num_workers=config.NUM_WORKERS
    )
    
    ckpt = load(config.BEST_CHECKPOINT, map_location=device, weights_only=False)
    
    model = UNetModel(n_ch=3, n_cl=2).to(device)
    model.load_state_dict(ckpt)  
    model.eval()
    
    #TODO: checkpoints
    
    with torch.zero_grad():
        for names, images in tqdm(loader_test):        
            images = images.to(device)
                    
            logits = model(images)
            preds = logits.argmax(dim=1).byte().cpu().numpy()
            
            for name, pred in zip(names, preds):
                Image.fromarray((mask * 255).)