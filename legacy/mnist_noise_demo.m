%% Noise-injection regularization proof of concept (MNIST)
% Simple MLP (fullyConnectedLayer + reluLayer) for digit classification.
% Custom training loop (dlarray + dlfeval manual differentiation); before the weight update,
% noise is injected into the gradient or the weights, comparing:
%   1) standard training without noise
%   2) weight-quantization noise (low-precision projection)
%   3) Gaussian/uniform gradient noise
% Validation accuracy and loss are tracked to analyze the regularization effect.
clear; clc; close all; rng(0);

%% ---- 1. Hyperparameters ----
hp.numEpochs     = 15;    % number of epochs
hp.miniBatchSize = 128;
hp.learnRate     = 0.05;
hp.momentum      = 0.9;
hp.trainEvalSubset = 10000;  % use first 10000 training images for eval (speed)
dataDir = './mnist_data';

%% ---- 2. Noise configurations (comparison groups) ----
% cfg.mode: 'none' | 'weight-quant' | 'weight-gaussian' |
%           'grad-gaussian' | 'grad-uniform'
cfg(1).name    = 'baseline';     cfg(1).mode = 'none';
cfg(2).name    = 'quant-4bit';   cfg(2).mode = 'weight-quant';   cfg(2).numBits = 4;
cfg(3).name    = 'grad-gauss';   cfg(3).mode = 'grad-gaussian';  cfg(3).level   = 0.5;
cfg(4).name    = 'grad-uniform'; cfg(4).mode = 'grad-uniform';   cfg(4).level   = 0.5;

%% ---- 3. Data ----
[XTrain, YTrain, XTest, YTest] = loadMNIST(dataDir);

%% ---- 4. Train each configuration ----
results = cell(1, numel(cfg));
for c = 1:numel(cfg)
    fprintf('\n===== Training: %s =====\n', cfg(c).name);
    [net, hist] = trainWithNoise(cfg(c), XTrain, YTrain, XTest, YTest, hp);
    results{c}.net  = net;
    results{c}.hist = hist;
end

%% ---- 5. Learning curves ----
colors = lines(numel(cfg));
figure('Name', 'LearningCurves');
tiledlayout(1, 2);
nexttile; hold on; grid on;
for c = 1:numel(cfg)
    plot(results{c}.hist.testAcc, 'Color', colors(c,:), 'LineWidth', 1.5);
end
xlabel('Epoch'); ylabel('Test accuracy');
title('Test accuracy trajectory'); legend({cfg.name}, 'Location', 'southeast');
nexttile; hold on; grid on;
for c = 1:numel(cfg)
    plot(results{c}.hist.testLoss, 'Color', colors(c,:), 'LineWidth', 1.5);
end
xlabel('Epoch'); ylabel('Test loss');
title('Test loss trajectory'); legend({cfg.name}, 'Location', 'northeast');
saveas(gcf, 'fig_mnist_noise_curves.png');

%% ---- 6. Final accuracy and generalization-gap comparison ----
finalTrain = cellfun(@(r) r.hist.trainAcc(end), results);
finalTest  = cellfun(@(r) r.hist.testAcc(end),  results);
gap        = finalTrain - finalTest;

figure('Name', 'AccuracyBar');
tiledlayout(1, 2);
nexttile; hold on; grid on;
b = bar(categorical({cfg.name}), [finalTrain' finalTest']);
ylabel('Accuracy'); title('Final train/test accuracy');
legend({'Train', 'Test'}, 'Location', 'southwest');
nexttile; hold on; grid on;
bar(categorical({cfg.name}), gap');
ylabel('Generalization gap (train-test)'); title('Generalization gap (smaller = stronger regularization)');
saveas(gcf, 'fig_mnist_noise_gap.png');

%% ---- 7. Summary ----
fprintf('\n===== Results summary =====\n');
fprintf('%-12s %-10s %-10s %-10s\n', 'config', 'train acc', 'test acc', 'gap');
for c = 1:numel(cfg)
    fprintf('%-12s %-10.4f %-10.4f %-10.4f\n', ...
        cfg(c).name, finalTrain(c), finalTest(c), gap(c));
end

%% ==================== Local functions ====================

function layers = buildMLP()
% simple fully-connected network: 784 -> 256 -> 128 -> 10 (softmax)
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

        % (1) forward + backward: compute loss and gradient (manual differentiation)
        [loss, grad] = dlfeval(@modelLoss, net, dlX, T);

        % (2) noise injection (before the weight update)
        switch cfg.mode
            case 'none'
                % no noise
            case 'grad-gaussian'
                grad = addGradNoise(grad, cfg.level, 'gaussian');
            case 'grad-uniform'
                grad = addGradNoise(grad, cfg.level, 'uniform');
            case 'weight-gaussian'
                net = addWeightNoise(net, cfg.level);
            case 'weight-quant'
                net = quantizeWeights(net, cfg.numBits);
        end

        % (3) update weights
        [net, velocity] = sgdmupdate(net, grad, velocity, hp.learnRate, hp.momentum);
    end

    % per-epoch evaluation (weight-quant quantizes before eval to reflect the low-precision model)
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
% add noise to gradients: noise RMS = level * gradient RMS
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
% add Gaussian noise to weights: noise RMS = level * weight RMS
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
% weight quantization: project weights onto a low-precision grid; the error is the injected noise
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
