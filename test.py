import torch
from model import Model
from utils import split_into_batch, read_batch_video_sync

device = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    model = Model(num_classes=3)
    model.load_state_dict(torch.load('ckpts/epoch_2.pth'))
    model = model.to(device)
    model.eval()

    with open('data/val.txt')as fi:
        items = fi.read().strip().split('\n')

    batches = split_into_batch(items, batch_size=1)
    n_total = 0
    n_acc = 0

    for batch in batches:
        images, labels = read_batch_video_sync(batch, train=False)
        images = images.to(device).float()/255.0
        labels = labels.to(device)
        with torch.no_grad():
            output = model(images)

        n_total += labels.size(0)
        predicted_labels = output.argmax(dim=1)
        n_acc += (predicted_labels == labels).sum().item()
        for idx,item in enumerate(batch):
            (video_path, label) = item.split()
            label = int(label)
            if predicted_labels[idx].item() != label:
                print(f'{video_path} : {predicted_labels[idx].item()} / {label}')
        
        print(n_acc, n_total)

    print(f'Accuracy: {n_acc/n_total:.4f}')

if __name__ == '__main__':
    main()