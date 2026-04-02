import os
import concurrent.futures
import torch
import torch.nn as nn
from torch.optim import SGD
from model import Model
from random import shuffle
from utils import split_into_batch, read_batch_video_sync

device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs('ckpts', exist_ok=True)

def main():
    model = Model(num_classes=3)
    model.backbone.load_state_dict(torch.load('ircsn_from_scratch_r152_ig65m_20200807-771c4135.pth')) #https://download.openmmlab.com/mmaction/recognition/csn/ircsn_from_scratch_r152_ig65m_20200807-771c4135.pth
    model = model.to(device)

    optimizer = SGD(model.parameters(), lr=2.5e-4, momentum=0.9, weight_decay=1e-4)

    with open('data/train.txt')as fi:
        items = fi.read().strip().split('\n')

    mini_batch_size = 4
    gradient_accumulation_steps = 8
    executor = concurrent.futures.ThreadPoolExecutor()

    for epoch in range(3):
        shuffle(items)
        acc_loss = 0
        batches = split_into_batch(items, batch_size=mini_batch_size)
        images, labels = read_batch_video_sync(batches[0])

        for idx in range(len(batches)):
            images = images.to(device).float()/255.0
            labels = labels.to(device)

            if idx + 1 < len(batches):
                future = executor.submit(read_batch_video_sync, batches[idx + 1])
            else:
                future = None

            output = model(images)
            loss = nn.functional.cross_entropy(output, labels, reduction="sum")/32
            loss.backward()
            acc_loss += loss.item()

            if future is not None:
                images, labels = future.result()

            if idx % gradient_accumulation_steps == gradient_accumulation_steps - 1:
                optimizer.step()
                optimizer.zero_grad()
                print(f'Epoch : {epoch+1}, Step: {idx+1-gradient_accumulation_steps}-{idx}, acc_loss: {acc_loss:.4f}')
                acc_loss = 0

        torch.save(model.state_dict(), f'ckpts/epoch_{epoch+1}.pth')

if __name__ == '__main__':
    main()