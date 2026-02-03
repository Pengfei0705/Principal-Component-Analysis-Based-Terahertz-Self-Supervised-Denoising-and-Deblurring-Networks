clear; close all; clc;

load wood;
A = Raw_0;

%% === 参数设置 ===
num_components = 5;      % 主成分数量 r
psf_size = 5;             % PSF 尺寸
psf_sigma = 1;            % PSF 模糊程度
deblur_iter = 10;         % RL去模糊迭代次数

%% === 载入 THz 图像数据 ===
% 示例：随机生成 H×W×B 的模拟 THz 图像
[H, W, B] = size(A);  % 高，宽，波段数
Y = A;       % 实际中这里换成你的图像 cube，例如：load('yourdata.mat')

Y_2D = reshape(Y, [], B)';  % 变成 B × N (每列为一个像素)

%% === Step 1: PCA 降维 ===
[coeff, score, ~] = pca(Y_2D');  % 输入为 N×B
E = coeff(:, 1:num_components); % B × r
Z = E' * Y_2D;                   % r × N 投影后的 eigen-images

%% === Step 2: 构造 PSF ===
psf = fspecial('gaussian', psf_size, psf_sigma);

%% === Step 3: 去模糊 & 去噪 ===
% Z_clean = zeros(size(Z));
% for i = 1:num_components
%     fprintf('处理第 %d 个主成分图像...\n', i);
%     
%     % reshape 成图像
%     img = reshape(Z(i, :), H, W);
%     img2(:,:,i) = img;
% 
%     % 1) 非盲去模糊（使用RL）
%     img_deblur = deconvlucy(img, psf, deblur_iter);
% 
%     % 2) 去噪（非局部均值滤波）
%     img_denoise = imnlmfilt(img_deblur);
%     img3(:,:,i) = img_denoise;
% 
%     % 存回清晰图像
%     Z_clean(i, :) = img_denoise(:)';
% end

load wd2_PCA;

Z_clean = zeros(size(Z));
for i = 1:num_components
    fprintf('处理第 %d 个主成分图像...\n', i);
    
    % 存回清晰图像
    img_denoise = cl(:,:,i);
    Z_clean(i, :) = img_denoise(:)';
end

%% === Step 4: 重建清晰的 HS 图像 ===
Y_clean_2D = E * Z_clean;       % B × N
Y_clean = reshape(Y_clean_2D', H, W, B);  % H × W × B

%% === 显示结果对比 ===
band_to_show = 15;  % 选择一个波段可视化
figure;
subplot(1,2,1); imshow(Y(:,:,band_to_show), []); title('原始模糊图像');
subplot(1,2,2); imshow(Y_clean(:,:,band_to_show), []); title('清晰重建图像');
