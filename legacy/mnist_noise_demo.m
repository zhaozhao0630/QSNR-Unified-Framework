%% 噪声注入正则化概念验证 (MNIST)
% 用简单 MLP (fullyConnectedLayer + reluLayer) 做手写数字分类。
% 自定义训练循环 (dlarray + dlfeval 手动微分), 在更新权重之前,
% 对"梯度"或"权重"注入噪声, 对比:
%   1) 无噪声标准训练
%   2) 权重量化噪声 (低精度投影, 即量化噪声)
%   3) 梯度高斯/均匀噪声
% 观察验证准确率与损失曲线, 分析噪声的正则化 (收敛/泛化) 效果。
clear; clc; close all; rng(0);

%% ---- 1. 超参数 ----
hp.numEpochs     = 15;    % 训练轮数
hp.miniBatchSize = 128;
hp.learnRate     = 0.05;
hp.momentum      = 0.9;
hp.trainEvalSubset = 10000;  % 训练集评估时用前 10000 张 (加速)
dataDir = './mnist_data';

%% ---- 2. 噪声配置 (对比组) ----
% cfg.mode: 'none' | 'weight-quant' | 'weight-gaussian' |
%           'grad-gaussian' | 'grad-uniform'
cfg(1).name    = 'baseline';     cfg(1).mode = 'none';
cfg(2).name    = 'quant-4bit';   cfg(2).mode = 'weight-quant';   cfg(2).numBits = 4;
cfg(3).name    = 'grad-gauss';   cfg(3).mode = 'grad-gaussian';  cfg(3).level   = 0.5;
cfg(4).name    = 'grad-uniform'; cfg(4).mode = 'grad-uniform';   cfg(4).level   = 0.5;

%% ---- 3. 数据 ----
[XTrain, YTrain, XTest, YTest] = loadMNIST(dataDir);

%% ---- 4. 训练各配置 ----
results = cell(1, numel(cfg));
for c = 1:numel(cfg)
    fprintf('\n===== 训练: %s =====\n', cfg(c).name);
    [net, hist] = trainWithNoise(cfg(c), XTrain, YTrain, XTest, YTest, hp);
    results{c}.net  = net;
    results{c}.hist = hist;
end

%% ---- 5. 学习曲线 ----
colors = lines(numel(cfg));
figure('Name', 'LearningCurves');
tiledlayout(1, 2);
nexttile; hold on; grid on;
for c = 1:numel(cfg)
    plot(results{c}.hist.testAcc, 'Color', colors(c,:), 'LineWidth', 1.5);
end
xlabel('Epoch'); ylabel('测试准确率');
title('测试准确率轨迹'); legend({cfg.name}, 'Location', 'southeast');
nexttile; hold on; grid on;
for c = 1:numel(cfg)
    plot(results{c}.hist.testLoss, 'Color', colors(c,:), 'LineWidth', 1.5);
end
xlabel('Epoch'); ylabel('测试损失');
title('测试损失轨迹'); legend({cfg.name}, 'Location', 'northeast');
saveas(gcf, 'fig_mnist_noise_curves.png');

%% ---- 6. 最终准确率与泛化间隙对比 ----
finalTrain = cellfun(@(r) r.hist.trainAcc(end), results);
finalTest  = cellfun(@(r) r.hist.testAcc(end),  results);
gap        = finalTrain - finalTest;

figure('Name', 'AccuracyBar');
tiledlayout(1, 2);
nexttile; hold on; grid on;
b = bar(categorical({cfg.name}), [finalTrain' finalTest']);
ylabel('准确率'); title('最终 训练/测试 准确率');
legend({'训练', '测试'}, 'Location', 'southwest');
nexttile; hold on; grid on;
bar(categorical({cfg.name}), gap');
ylabel('泛化间隙 (训练-测试)'); title('泛化间隙 (越小正则化越强)');
saveas(gcf, 'fig_mnist_noise_gap.png');

%% ---- 7. 汇总 ----
fprintf('\n===== 结果汇总 =====\n');
fprintf('%-12s %-10s %-10s %-10s\n', '配置', '训练准确率', '测试准确率', '泛化间隙');
for c = 1:numel(cfg)
    fprintf('%-12s %-10.4f %-10.4f %-10.4f\n', ...
        cfg(c).name, finalTrain(c), finalTest(c), gap(c));
end

%% ==================== 本地函数 ====================

function layers = buildMLP()
% 简单全连接网络: 784 -> 256 -> 128 -> 10 (softmax)
layers = [
    featureInputLayer(784, 'Normalization', 'none', 'Name', 'input')
    fullyConnectedLayer(256, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(128, 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(10, 'Name', 'fc3')
    softmaxLayer('Name', 'softmax')
    ];
end

function [net, hist] = trainWithNoise(cfg, XTrain, YTrain, XTest, YTest, hp)
net = dlnetwork(buildMLP());
numObs = size(XTrain, 2);
numIterPerEpoch = floor(numObs / hp.miniBatchSize);
velocity = [];

hist.trainLoss = zeros(1, hp.numEpochs);
hist.trainAcc  = zeros(1, hp.numEpochs);
hist.testLoss  = zeros(1, hp.numEpochs);
hist.testAcc   = zeros(1, hp.numEpochs);

for epoch = 1:hp.numEpochs
    idx = randperm(numObs);
    for iter = 1:numIterPerEpoch
        mbIdx = idx((iter-1)*hp.miniBatchSize+1 : iter*hp.miniBatchSize);
        dlX = dlarray(XTrain(:, mbIdx), 'CB');
        T = oneHot(YTrain(mbIdx));

        % (1) 前向 + 反向: 计算损失与梯度 (手动微分)
        [loss, grad] = dlfeval(@modelLoss, net, dlX, T);

        % (2) 噪声注入 (在更新权重之前)
        switch cfg.mode
            case 'none'
                % 无噪声
            case 'grad-gaussian'
                grad = addGradNoise(grad, cfg.level, 'gaussian');
            case 'grad-uniform'
                grad = addGradNoise(grad, cfg.level, 'uniform');
            case 'weight-gaussian'
                net = addWeightNoise(net, cfg.level);
            case 'weight-quant'
                net = quantizeWeights(net, cfg.numBits);
        end

        % (3) 更新权重
        [net, velocity] = sgdmupdate(net, grad, velocity, hp.learnRate, hp.momentum);
    end

    % 每轮评估 (weight-quant 模式在评估前量化权重, 反映低精度模型)
    netEval = net;
    if strcmp(cfg.mode, 'weight-quant')
        netEval = quantizeWeights(netEval, cfg.numBits);
    end
    [hist.trainLoss(epoch), hist.trainAcc(epoch)] = evaluateModel(netEval, XTrain, YTrain, hp.miniBatchSize, hp.trainEvalSubset);
    [hist.testLoss(epoch),  hist.testAcc(epoch)]  = evaluateModel(netEval, XTest,  YTest,  hp.miniBatchSize, Inf);
    fprintf('  %-12s epoch %2d/%d  trainAcc=%.4f  testAcc=%.4f\n', ...
        cfg.name, epoch, hp.numEpochs, hist.trainAcc(epoch), hist.testAcc(epoch));
end
end

function [loss, grad] = modelLoss(net, dlX, T)
Y = forward(net, dlX);
loss = crossentropy(Y, T);
grad = dlgradient(loss, net.Learnables);
end

function [loss, acc] = evaluateModel(net, X, Y, miniBatchSize, maxObs)
numObs = size(X, 2);
if isfinite(maxObs) && maxObs < numObs
    numObs = maxObs;
end
loss = 0; correct = 0;
for i = 1:miniBatchSize:numObs
    idx = i:min(i+miniBatchSize-1, numObs);
    dlX = dlarray(X(:, idx), 'CB');
    T = oneHot(Y(idx));
    Ypred = forward(net, dlX);
    loss = loss + extractdata(crossentropy(Ypred, T)) * numel(idx);
    [~, pred] = max(extractdata(Ypred), [], 1);
    correct = correct + sum(pred == Y(idx)');
end
loss = loss / numObs;
acc  = correct / numObs;
end

function grad = addGradNoise(grad, level, noiseType)
% 对梯度叠加噪声: 噪声 RMS = level * 梯度 RMS
for i = 1:height(grad)
    g   = grad.Value{i};
    gd  = extractdata(g);
    rms = sqrt(mean(gd(:).^2));
    if rms == 0
        continue;
    end
    if strcmp(noiseType, 'gaussian')
        n = rms * level * randn(size(gd), 'like', gd);
    else
        n = rms * level * sqrt(3) * (2*rand(size(gd), 'like', gd) - 1);
    end
    grad.Value{i} = g + n;
end
end

function net = addWeightNoise(net, level)
% 对权重叠加高斯噪声: 噪声 RMS = level * 权重 RMS
for i = 1:height(net.Learnables)
    w   = net.Learnables.Value{i};
    wd  = extractdata(w);
    rms = sqrt(mean(wd(:).^2));
    if rms == 0
        continue;
    end
    n = rms * level * randn(size(wd), 'like', wd);
    net.Learnables.Value{i} = w + n;
end
end

function net = quantizeWeights(net, numBits)
% 权重量化: 将权重投影到低精度均匀网格, 量化误差即注入的噪声
if numBits >= 32
    return;
end
QMax = 2^(numBits - 1) - 1;
for i = 1:height(net.Learnables)
    if net.Learnables.Parameter(i) == "Weights"
        w     = net.Learnables.Value{i};
        wd    = extractdata(w);
        scale = max(abs(wd(:))) / QMax;
        if scale == 0
            scale = 1;
        end
        net.Learnables.Value{i} = dlarray(round(wd / scale) * scale, dims(w));
    end
end
end

function T = oneHot(labels)
numClasses = 10;
T = zeros(numClasses, numel(labels), 'single');
idx = sub2ind(size(T), labels(:)', 1:numel(labels));
T(idx) = 1;
end
