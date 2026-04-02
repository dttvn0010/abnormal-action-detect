import av
from random import randint, random
import numpy as np
import cv2
import torch

def random_color(frame, brightness=0.2, contrast=0.2):
    if random() < 0.25:
        frame = (frame[..., 0] * 0.299 + frame[..., 1] * 0.587 + frame[..., 2] * 0.114).astype(np.uint8)
        return np.stack([frame, frame, frame], axis=-1)

    # Random brightness
    if brightness > 0:
        factor = 1.0 + np.random.uniform(-brightness, brightness)
        frame = np.clip(frame * factor, 0, 255).astype(np.uint8)

    # Random contrast
    if contrast > 0:
        factor = 1.0 + np.random.uniform(-contrast, contrast)
        mean = np.mean(frame, axis=(1, 2), keepdims=True)
        frame = np.clip((frame - mean) * factor + mean, 0, 255).astype(np.uint8)

    return frame

def read_video(video_path: str, max_frame=30, train=True):
    container = av.open(video_path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    stream.thread_count = 0   # 0 = auto (use all cores)

    frames = []

    for frame in container.decode(video=0):
        img = frame.to_ndarray(format="rgb24")
        frames.append(img)

    frames = [
        frames[round(i * (len(frames)-1) / (max_frame-1))] for i in range(max_frame)
    ]

    h,w = frames[0].shape[:2]
    sz = max(h,w)

    if train:
        sz += sz//10
        dx = randint(-w//10, (sz-w)//2)
        dy = randint(-h//10, (sz-h)//2)
    else:
        dx = (sz - w) // 4
        dy = (sz - h) // 4

    if dx < 0:
        frames = [frame[:, -dx:w-dx, :] for frame in frames]
        dx = 0

    if dy < 0:
        frames = [frame[-dy:h-dy, :, :] for frame in frames]
        dy = 0
    
    h,w = frames[0].shape[:2]
    resized_frames = []

    for frame in frames:
        resized_frame = 112 * np.ones((h + 2*dy, w + 2*dx, 3), dtype=np.uint8)
        resized_frame[dy:dy+h, dx:dx+w] = frame
        resized_frames.append(cv2.resize(resized_frame, (256, 256)))  # Resize to (H, W)

    frames = np.stack(resized_frames, axis=0)  # (T, H, W, C)

    if train:
        frames = random_color(frames)  # Apply random color augmentation
        if random() < 0.5:
            frames = np.flip(frames, axis=2).copy()  # Random horizontal flip

    frames = frames.transpose(3, 0, 1, 2)  # (C, T, H, W)
    return torch.from_numpy(frames)


def read_batch_video_sync(batch, train=True):
    images = []
    labels = []
    for item in batch:
        video_path, label = item.split()
        label = int(label)
        images.append(read_video(video_path, train=train))
        labels.append(label)
    
    images = torch.stack(images, dim=0)
    labels = torch.tensor(labels)
    return images, labels

def split_into_batch(items, batch_size=4):
    batches = []
    while len(items) > 0:
        batch = items[:batch_size]
        items = items[batch_size:]
        batches.append(batch)
    return batches
