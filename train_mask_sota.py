import os, json, math, time, csv, random
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from PIL import Image

# =====================================================
# CONFIG
# =====================================================
ARCH = os.getenv("ARCH", "resnet50")   # "resnet50" | "efficientnet_b0"
IMG  = int(os.getenv("IMG", "300"))    
BATCH= int(os.getenv("BATCH","32"))
EPOCHS= int(os.getenv("EPOCHS","40"))
LR   = float(os.getenv("LR","3e-4"))
PATIENCE = int(os.getenv("PATIENCE","5"))
LABEL_SMOOTH = 0.05
WARMUP_EPOCHS = 2
NUM_WORKERS = 0     
SEED=42
torch.manual_seed(SEED); np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT = Path(__file__).resolve().parent
DATA_TRAIN = ROOT/"mask_dataset"/"train"
DATA_TEST  = ROOT/"mask_dataset"/"test"
MODELS_DIR = ROOT/"models"; MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR= ROOT/"reports"; REPORTS_DIR.mkdir(exist_ok=True)

print("device =", device)

# =====================================================
# MAIN
# =====================================================
def main():
    mean, std = [0.485,0.456,0.406], [0.229,0.224,0.225]

    # --- AUGMENTATION: หมุน 0–360° + ซูม + พลิก + Erase ---
    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(IMG, scale=(0.6, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomAffine(
            degrees=(-180, 180),     #  หมุนได้ 0–360°
            translate=(0.1, 0.1),    #  ขยับภาพ
            scale=(0.8, 1.2),        #  ซูมเข้าออก
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(0.25, 0.25, 0.2, 0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.25, scale=(0.02,0.1), ratio=(0.3,3.3), value="random"),
    ])

    tf_eval  = transforms.Compose([
        transforms.Resize(int(IMG*1.15)),
        transforms.CenterCrop(IMG),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # --- DATASETS ---
    train_ds = datasets.ImageFolder(DATA_TRAIN, transform=tf_train)
    val_ds   = datasets.ImageFolder(DATA_TEST,  transform=tf_eval)
    test_ds  = val_ds
    class_names = train_ds.classes
    num_classes = len(class_names)
    (MODELS_DIR/"classes.json").write_text(json.dumps(class_names))
    print("classes:", class_names)

    labels = [y for _,y in train_ds.samples]
    counts = np.bincount(labels, minlength=num_classes)
    cls_weights = counts.max()/np.maximum(counts,1)
    sample_w = [cls_weights[y] for y in labels]
    sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)

    train_ld = DataLoader(train_ds, batch_size=BATCH, sampler=sampler)
    val_ld   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False)
    test_ld  = DataLoader(test_ds,  batch_size=BATCH, shuffle=False)

    # --- MODEL ---
    def build_model(arch, ncls):
        if arch=="resnet50":
            m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            m.fc = nn.Linear(m.fc.in_features, ncls)
            return m
        elif arch=="efficientnet_b0":
            m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            m.classifier[1] = nn.Linear(m.classifier[1].in_features, ncls)
            return m
        else:
            raise ValueError("Unknown ARCH")

    model = build_model(ARCH, num_classes).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params:,}")

    for n,p in model.named_parameters(): p.requires_grad = False
    if ARCH=="resnet50": 
        for p in model.fc.parameters(): p.requires_grad = True
    else: 
        for p in model.classifier.parameters(): p.requires_grad = True

    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cls_weights, dtype=torch.float32).to(device),
                                    label_smoothing=LABEL_SMOOTH)
    optimizer = optim.AdamW(filter(lambda p:p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4)

    def cosine_lr(it, iters, base_lr):
        return 0.5*(1+math.cos(math.pi*it/iters))*base_lr

    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    # --- PREVIEW AUGMENTATION (สุ่มภาพตัวอย่างก่อนเทรน) ---
    print("Generating augmentation preview ...")
    preview_dir = REPORTS_DIR
    os.makedirs(preview_dir, exist_ok=True)
    sample_indices = random.sample(range(len(train_ds)), 6)
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for ax, idx in zip(axes.flatten(), sample_indices):
        img_path, label = train_ds.samples[idx]
        img = Image.open(img_path).convert("RGB")
        aug_img = tf_train(img)  # ผ่าน augmentation จริง
        aug_img = aug_img.permute(1,2,0).numpy()
        aug_img = np.clip((aug_img * np.array(std) + np.array(mean)), 0, 1)
        ax.imshow(aug_img)
        ax.set_title(f"{class_names[label]}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(preview_dir / "augmentation_samples.png", dpi=160)
    plt.close()
    print("Augmentation preview saved -> reports/augmentation_samples.png")

    # --- TRAIN LOOP ---
    history = []
    def run_epoch(dl, train=True):
        start_time = time.time()
        if train: model.train()
        else: model.eval()
        tot=correct=n=0
        for x,y in dl:
            x,y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True) if train else None
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits = model(x)
                loss = criterion(logits,y)
            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            tot += loss.item()*x.size(0)
            correct += (logits.argmax(1)==y).sum().item()
            n += x.size(0)
        elapsed = time.time() - start_time
        return tot/n, correct/n, elapsed

    best_acc=0.0; best_state=None; wait=0
    total_steps = EPOCHS*len(train_ld); step=0
    t0 = time.time()

    for ep in range(1,EPOCHS+1):
        for param_group in optimizer.param_groups:
            if ep <= WARMUP_EPOCHS:
                param_group["lr"] = LR * ep / WARMUP_EPOCHS
            else:
                param_group["lr"] = cosine_lr(step, total_steps, LR)
        tr_loss,tr_acc,tr_time = run_epoch(train_ld, train=True); step += len(train_ld)
        va_loss,va_acc,va_time = run_epoch(val_ld, train=False)
        lr_now = optimizer.param_groups[0]['lr']
        print(f"Epoch {ep:02d} | tr_acc={tr_acc:.3f} val_acc={va_acc:.3f} | time={tr_time:.1f}s | lr={lr_now:.2e}")
        history.append([ep, tr_acc, va_acc, tr_loss, va_loss, lr_now, tr_time])

        if va_acc>best_acc: 
            best_acc,best_state,wait = va_acc, {k:v.cpu() for k,v in model.state_dict().items()},0
        else:
            wait += 1
            if wait>=PATIENCE:
                print("Early stopping."); break

    print("Unfreezing backbone for fine-tuning …")
    for p in model.parameters(): p.requires_grad = True
    optimizer = optim.AdamW(model.parameters(), lr=LR/10, weight_decay=1e-4)
    wait=0
    for ep in range(EPOCHS+1, EPOCHS+21):
        for g in optimizer.param_groups:
            g["lr"] = cosine_lr(ep-EPOCHS, 20, LR/10)
        tr_loss,tr_acc,tr_time = run_epoch(train_ld, train=True)
        va_loss,va_acc,va_time = run_epoch(val_ld, train=False)
        lr_now = optimizer.param_groups[0]['lr']
        print(f"[FT] Epoch {ep:02d} | tr_acc={tr_acc:.3f} val_acc={va_acc:.3f} | time={tr_time:.1f}s | lr={lr_now:.2e}")
        history.append([ep, tr_acc, va_acc, tr_loss, va_loss, lr_now, tr_time])
        if va_acc>best_acc: 
            best_acc,best_state,wait = va_acc, {k:v.cpu() for k,v in model.state_dict().items()},0
        else:
            wait += 1
            if wait>=PATIENCE: 
                print("FT Early stopping."); break

    t1 = time.time()
    total_time = (t1 - t0) / 60
    print(f"Training finished in {total_time:.2f} minutes")

    # --- SAVE MODEL ---
    model.load_state_dict(best_state)
    model = model.to("cpu")
    ckpt = MODELS_DIR/f"mask_{ARCH}.pth"
    torch.save(model.state_dict(), ckpt)
    print("Saved ->", ckpt, " best_val_acc=", round(best_acc,4))

    # --- SAVE HISTORY ---
    csv_path = REPORTS_DIR/f"training_history_{ARCH}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch","train_acc","val_acc","train_loss","val_loss","lr","time_sec"])
        writer.writerows(history)
    print("History ->", csv_path)

    # --- GRAPHS ---
    hist = np.array(history)
    plt.figure(figsize=(6,4))
    plt.plot(hist[:,0], hist[:,1], label="Train Acc")
    plt.plot(hist[:,0], hist[:,2], label="Val Acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.tight_layout()
    plt.savefig(REPORTS_DIR/f"accuracy_curve_{ARCH}.png",dpi=160); plt.close()

    plt.figure(figsize=(6,4))
    plt.plot(hist[:,0], hist[:,3], label="Train Loss")
    plt.plot(hist[:,0], hist[:,4], label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.tight_layout()
    plt.savefig(REPORTS_DIR/f"loss_curve_{ARCH}.png",dpi=160); plt.close()

    # --- REPORT SUMMARY ---
    summary_path = REPORTS_DIR/f"training_summary_{ARCH}.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {ARCH}\n")
        f.write(f"Total Parameters: {total_params:,}\n")
        f.write(f"Best Validation Accuracy: {best_acc:.3f}\n")
        f.write(f"Training Time (min): {total_time:.2f}\n")
        f.write(f"Dataset: {DATA_TRAIN}\n")
    print("Summary ->", summary_path)

# =====================================================
if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()





