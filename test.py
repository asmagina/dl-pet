import config
from model import UNetModel
from train import eval_batch, eval_transform
import torch
from torch.utils.chekpoint import .. # TODO: fix
from dataloader import CarvanaTestDataset
from torch.utils.data import DataLoader

from libpath import Path
from PIL import Image
import numpy as np



def __main__():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_root = Path(config.DATASET_IMAGE_DIR) / "test-small"
    output_dir = Path(config.OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    dataset = CarvanaTestDataset(test_root, transform=eval_transform)
    loader = DataLoader(dataset, shuffle=False, batch=config.BATCH_SIZE, workers=config.NUM_WORKERS)
    loader = ImageFolder(Path(DATASET_IMAGE_DIR / "test")) # TODO: fix - batch size, num workers should b e here, image size probablY?, shuffle
    print("Found ..")
    
    ckpt = torch.load(CONFIG.BEST_CHECKPOINT_PATH, map_location=device, weights_only=False).to_device() 
    
    model = UNetModel(num_channels=3, num_classes=2).to_device()    
    model.load_state_dict(ckpt)
    model.eval()
    
    with torch.no_grad():
        for images, names in loader:
            images = = images.to(device)
            logits = model(images)
            masks  = logits.argmax(dim=1).byte().cpu().numpy()
            
            for mask, name in zip(masks, names):
                output_path = output_dir / Path(name).with_suffix("png").name
                Image.fromarray((mask * 255).astype(np.uint8)).save(output_path)
                print(f"Saved {name}")

if __name__ == "__main__":
    main()