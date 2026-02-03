import cv2
import os
import argparse
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
import matplotlib.pyplot as plt
from models import UNet
from utils import *

# python test_AWGN2.py --logdir logs/logs/R2R_15 --test_data test --test_noiseL 0 --alpha 1.5 --training R2R
# python test_AWGN2.py --logdir logs/logs/R2R_25 --test_data test --test_noiseL 25 --alpha 1.5 --training R2R
# python test_AWGN2.py --logdir logs/logs/N2C_25 --test_data test --test_noiseL 0 --alpha 1.5 --training N2C

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

parser = argparse.ArgumentParser(description="UNet")
parser.add_argument("--logdir", type=str, default="logs/logs/R2R_50", help='path of log files')
parser.add_argument("--test_data", type=str, default='test', help='test dataset')
parser.add_argument("--test_noiseL", type=float, default=50, help='noise level used on test set')
parser.add_argument("--alpha", type=float, default=1.5, help='R2R recorruption parameter')
parser.add_argument("--training", type=str, default="R2R", help='R2R or N2C')
opt = parser.parse_args()


def generate_low_freq_noise_torch(size):
    # Generate low-frequency noise directly on GPU.
    # Generate frequency domain noise
    freq_noise = torch.randn(size, dtype=torch.float32, device='cuda')

    # Low-pass filter to retain only low frequencies
    X, Y = torch.meshgrid(torch.arange(size[0], device='cuda'), torch.arange(size[1], device='cuda'), indexing='ij')
    centerX, centerY = size[0] // 2, size[1] // 2
    radius = min(centerX, centerY) / 8
    mask = torch.sqrt((X - centerX) ** 2 + (Y - centerY) ** 2) >= radius

    # Apply low-pass filter
    freq_noise = torch.fft.fftshift(torch.fft.fft2(freq_noise))
    freq_noise[~mask] = 0
    freq_noise = torch.fft.ifft2(torch.fft.ifftshift(freq_noise))
    low_freq_noise = torch.real(freq_noise)

    return low_freq_noise

def normalize(data):
    return data/255.

def main():
    # Build model
    print('Loading model ...\n')
    net = UNet()
    device_ids = [0]
    model = nn.DataParallel(net, device_ids=device_ids).cuda()
    checkpoint = torch.load(os.path.join(opt.logdir, 'checkpoint.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # load data info
    print('Loading data info ...\n')
    files_source = glob.glob(os.path.join('data', opt.test_data, '*.png'))
    files_source.sort()
    if len(files_source) == 0:
        print(f"No images found in directory: {os.path.join('data', opt.test_data)}")
        return

    # process data
    psnr_test = 0
    for f in files_source:
        # image
        Img = cv2.imread(f)
        if Img is None:
            print(f"Error loading image: {f}")
            continue
        Img = cv2.resize(Img, (512, 512))
        Img = normalize(np.float32(Img[:, :, 0]))
        Img = np.expand_dims(Img, 0)
        Img = np.expand_dims(Img, 1)

        ISource = torch.tensor(Img, dtype=torch.float32).cuda()
        noise = opt.test_noiseL / 255. * generate_low_freq_noise_torch(ISource.size()).cuda()
        INoisy = ISource + noise

        out_test = None
        out_test2 = None

        if opt.training == 'R2R':
            alpha = opt.alpha
            aver_num = 50
            eps = opt.test_noiseL/255.
            
            for test_j in range(aver_num):
                INoisy_pert = INoisy + alpha*eps*generate_low_freq_noise_torch(ISource.size()).cuda()
                with torch.no_grad():
                    out_test_single = model(INoisy_pert)

                if isinstance(out_test_single, (list, tuple)) and len(out_test_single) == 2:
                    out1 = out_test_single[0].detach()
                    out2 = out_test_single[1].detach()
                else:
                    raise ValueError("模型返回值不是两个输出，请确认 forward 函数")

                if out_test is None:
                    out_test = out1
                    out_test2 = out2
                else:
                    out_test += out1
                    out_test2 += out2

            out_test = torch.clamp(out_test / aver_num, 0., 1.)
            out_test2 = torch.clamp(out_test2 / aver_num, 0., 1.)
            psnr = batch_PSNR(out_test, ISource, 1.)
            psnr_test += psnr

            # Convert tensors to numpy arrays
            ISource_np = ISource.cpu().numpy().squeeze()
            INoisy_np = INoisy.cpu().numpy().squeeze()
            out_test_np = out_test.cpu().numpy().squeeze()
            out_test2_np = out_test2.cpu().numpy().squeeze()

        else:
            with torch.no_grad():  # this can save much memory
                outputs = model(INoisy)

            if isinstance(outputs, (list, tuple)) and len(outputs) == 2:
                Out = torch.clamp(outputs[0], 0., 1.)
                Out2 = torch.clamp(outputs[1], 0., 1.)
            else:
                Out = torch.clamp(outputs, 0., 1.)
                Out2 = None  # 没有第二个输出

            psnr = batch_PSNR(Out, ISource, 1.)
            psnr_test += psnr

            ISource_np = ISource.cpu().numpy().squeeze()
            INoisy_np = INoisy.cpu().numpy().squeeze()
            out_test_np = Out.cpu().numpy().squeeze()
            if Out2 is not None:
                out_test2_np = Out2.cpu().numpy().squeeze()
            else:
                out_test2_np = None

        print("%s PSNR %f" % (f, psnr))

        # Save images
        noisy_image_path = os.path.join('output', 'noisy', os.path.basename(f))
        denoised_image_path = os.path.join('output', 'denoised', os.path.basename(f))
        os.makedirs(os.path.dirname(noisy_image_path), exist_ok=True)
        os.makedirs(os.path.dirname(denoised_image_path), exist_ok=True)
        cv2.imwrite(noisy_image_path, (INoisy_np * 255).astype(np.uint8))
        cv2.imwrite(denoised_image_path, (out_test_np * 255).astype(np.uint8))

        if out_test2_np is not None:
            denoised_image_path2 = os.path.join('output', 'denoised2', os.path.basename(f))
            os.makedirs(os.path.dirname(denoised_image_path2), exist_ok=True)
            cv2.imwrite(denoised_image_path2, (out_test2_np * 255).astype(np.uint8))

        if out_test2_np is not None:
            fig, axs = plt.subplots(1, 4, figsize=(20, 5))
            axs[3].imshow(out_test2_np, cmap='gray')
            axs[3].set_title('Denoised Output 2')
            axs[3].axis('off')
        else:
            fig, axs = plt.subplots(1, 3, figsize=(15, 5))

        axs[0].imshow(ISource_np, cmap='gray')
        axs[0].set_title('Original Image')
        axs[0].axis('off')

        axs[1].imshow(INoisy_np, cmap='gray')
        axs[1].set_title('Noisy Image')
        axs[1].axis('off')

        axs[2].imshow(out_test_np, cmap='gray')
        axs[2].set_title('Denoised Output 1')
        axs[2].axis('off')

        plt.show()

    psnr_test /= len(files_source)
    print("\nPSNR on test data %f" % psnr_test)

if __name__ == "__main__":
    main()

