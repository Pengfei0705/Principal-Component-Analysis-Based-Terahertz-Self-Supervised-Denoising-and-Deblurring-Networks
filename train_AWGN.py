import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.utils as utils
from torch.autograd import Variable
from torch.utils.data import DataLoader
from models import UNet
from dataset import prepare_data, Dataset_train, Dataset_val
from utils import *
from datetime import datetime
import matplotlib.pyplot as plt

# python train_AWGN.py --prepare_data --noiseL 25 --val_noiseL 25 --training R2R
# python train_AWGN.py --prepare_data --noiseL 25 --val_noiseL 25 --training N2C
parser = argparse.ArgumentParser(description="UNet")
parser.add_argument("--prepare_data", action='store_true', help='run prepare_data or not')
parser.add_argument("--batchSize", type=int, default=16, help="Training batch size")
parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
parser.add_argument("--milestone", type=int, default=30, help="When to decay learning rate; should be less than epochs")
parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate")
parser.add_argument("--outf", type=str, default="logs", help='path of log files')
parser.add_argument("--noiseL", type=float, default=25, help='noise level; ignored when mode=B')
parser.add_argument("--alpha", type=float, default=1.5, help='alpha')
parser.add_argument("--val_noiseL", type=float, default=25, help='noise level used on validation set')
parser.add_argument("--gpu", type=int, default=0, help="gpu number")
parser.add_argument("--training", type=str, default="R2R", help='training type')


def high_freq_loss(pred, target):
    laplace_kernel = torch.tensor([[0, -1, 0],
                                   [-1, 4, -1],
                                   [0, -1, 0]], dtype=torch.float32, device=pred.device).unsqueeze(0).unsqueeze(0)
    pred_edge = F.conv2d(pred, laplace_kernel, padding=1)
    target_edge = F.conv2d(target, laplace_kernel, padding=1)
    return F.l1_loss(pred_edge, target_edge)

def generate_high_freq_noise(size):
    noise = torch.randn(size, dtype=torch.float32, device='cuda')
    noise.requires_grad = False  # ← 防止不必要的梯度追踪
    smooth = F.avg_pool2d(noise, kernel_size=9, stride=1, padding=4)
    return noise - smooth
def main():
    # Load dataset
    print('Loading dataset ...\n')

    sigma = opt.noiseL
    dataset_train = Dataset_train('train_sigma_%d' % 0)
    dataset_val = Dataset_val('val_%d_Set68' % 0)
    loader_train = DataLoader(dataset=dataset_train, num_workers=4, batch_size=opt.batchSize, shuffle=True)

    print("# of training samples: %d\n" % int(len(dataset_train)))

    # Build model
    net = UNet()
    net.apply(weights_init_kaiming)
    criterion = nn.MSELoss(reduction='mean')
    # Move to GPU
    device_ids = [0]
    model = nn.DataParallel(net, device_ids=device_ids).cuda()
    criterion.cuda()
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=opt.lr)
    # training
    alpha = opt.alpha
    MODEL_PATH = opt.outf + "/logs/%s_%d/" % (opt.training, sigma)
    os.makedirs(MODEL_PATH, exist_ok=True)

    loss_list = []
    psnr_list = []

    now = datetime.now()
    print('Start training.....', now.strftime("%H:%M:%S"))
    for epoch in range(opt.epochs):
        if epoch < opt.milestone:
            current_lr = opt.lr
        else:
            current_lr = opt.lr / 10.
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr
        print('learning rate %f' % current_lr)

        epoch_loss, epoch_psnr = 0, 0

        for i, data in enumerate(loader_train, 0):
            clean = data[0].cuda()
            noisy = data[1].cuda()

            # training step
            model.train()
            optimizer.zero_grad()

            if opt.training == 'R2R':
                eps = sigma / 255.
                pert = eps * generate_high_freq_noise(noisy.shape)
                input_train = noisy + alpha * pert
                target_train = noisy - pert / alpha

            elif opt.training == 'N2C':
                input_train = noisy
                target_train = clean

            out_train, out_train2 = model(input_train)

            loss1 = criterion(out_train, target_train)
            loss2 = criterion(out_train2, target_train)

            hf_loss1 = high_freq_loss(out_train, target_train)
            hf_loss2 = high_freq_loss(out_train2, target_train)
            hf_weight = 0.2  # 可调节，0.1 ~ 0.3 效果更稳

            loss = (1 - hf_weight) * (loss1 + loss2) / 2 + hf_weight * (hf_loss1 + hf_loss2) / 2

            loss.backward()
            optimizer.step()

            out_train_clamped = torch.clamp(out_train, 0., 1.)
            psnr_train = batch_PSNR(out_train_clamped, clean, 1.)

            epoch_loss += loss.item()
            epoch_psnr += psnr_train

            print(f"{opt.training} [epoch {epoch+1}][{i+1}/{len(loader_train)}] loss: {loss.item():.4f}  PSNR: {psnr_train:.4f}")
        # Average loss and PSNR for this epoch
        avg_loss = epoch_loss / len(loader_train)
        avg_psnr = epoch_psnr / len(loader_train)
        loss_list.append(avg_loss)
        psnr_list.append(avg_psnr)

        with open(os.path.join(MODEL_PATH, 'psnr_values.txt'), 'a') as f:
            f.write(f"Epoch {epoch + 1}: PSNR = {avg_psnr:.4f}\n")

        with open(os.path.join(MODEL_PATH, 'loss_values.txt'), 'a') as f:
            f.write(f"Epoch {epoch + 1}: Loss = {avg_loss:.4f}\n")

        # the end of each epoch
        if opt.training == 'R2R':
            if (epoch + 1) % 1 == 0 or epoch == 0:
                model.eval()
                # validate
                psnr_val, psnr_val_pert = 0, 0
                for k in range(len(dataset_val)):
                    img_val, imgn_val = dataset_val[k]
                    img_val = img_val.unsqueeze(0).cuda()
                    imgn_val = imgn_val.unsqueeze(0).cuda()

                    out_val_sum = 0
                    aver_num = 50
                    eps = opt.val_noiseL / 255.

                    for val_j in range(aver_num):
                        imgn_val_pert = imgn_val + alpha * eps * generate_high_freq_noise(imgn_val.shape)
                        with torch.no_grad():
                            out_val_single, _ = model(imgn_val_pert)  # 只用第一个输出评估PSNR
                        out_val_sum += out_val_single.detach()
                    out_val = torch.clamp(out_val_sum / aver_num, 0., 1.)
                    psnr_val_pert += batch_PSNR(out_val, img_val, 1.)

                    with torch.no_grad():
                        out_val, _ = model(imgn_val)
                        out_val = torch.clamp(out_val, 0., 1.)
                    psnr_val += batch_PSNR(out_val, img_val, 1.)

                psnr_val /= len(dataset_val)
                psnr_val_pert /= len(dataset_val)
                print(f"\n[epoch {epoch + 1}] PSNR_val: {psnr_val:.4f} PSNR_val_pert: {psnr_val_pert:.4f}")
        else:
            model.eval()
            # validate
            psnr_val = 0
            for k in range(len(dataset_val)):
                img_val, imgn_val = dataset_val[k]
                img_val = torch.unsqueeze(img_val, 0)
                imgn_val = torch.unsqueeze(imgn_val, 0)
                img_val, imgn_val = img_val.cuda(), imgn_val.cuda()
                with torch.no_grad():
                    out_val = torch.clamp(model(imgn_val), 0., 1.)
                psnr_val += batch_PSNR(out_val, img_val, 1.)

            psnr_val /= len(dataset_val)
            print("\n[epoch %d] PSNR_val: %.4f " % (epoch + 1, psnr_val))

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
        }, os.path.join(MODEL_PATH, 'checkpoint.pth'))
        now = datetime.now()
        print(f'Total training time..... {now.strftime("%H:%M:%S")}')

    # Plot loss and PSNR curves
    plt.figure(figsize=(12, 5))

    # Plot loss curve
    plt.subplot(1, 2, 1)
    plt.plot(range(1, opt.epochs + 1), loss_list, marker='o', color='b')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    # Plot PSNR curve
    plt.subplot(1, 2, 2)
    plt.plot(range(1, opt.epochs + 1), psnr_list, marker='o', color='r')
    plt.title('Training PSNR')
    plt.xlabel('Epoch')
    plt.ylabel('PSNR')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_PATH, 'training_curves.png'))
    plt.show()

    def show_high_freq(x, name='hf.png'):
        import matplotlib.pyplot as plt
        import cv2
        x_np = x.squeeze().detach().cpu().numpy()
        hf = x_np - cv2.GaussianBlur(x_np, (5, 5), 0)
        plt.imshow(hf, cmap='gray')
        plt.axis('off')
        plt.title('High-Frequency')
        plt.savefig(name)
        plt.close()


if __name__ == "__main__":
    opt = parser.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(opt.gpu)
    if opt.prepare_data is True:
        prepare_data(data_path='./data/', sigma=0, patch_size=128, stride=50, aug_times=1)
    main()