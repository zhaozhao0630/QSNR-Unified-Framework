%% QAT experiment: the regularization effect of quantization noise
% A custom quant layer (fakeQuantLayer) is inserted into backprop; across bit widths we compare:
%   1) train/test accuracy trajectories and the generalization gap
%   2) gradient-update variance (optimization stability)
%   3) loss landscape (PCA/t-SNE + contourf)
% Q-SNR links the quantization-noise level to generalization.
clear; clc; close all; rng(0);

%% ---- 1. Parameters ----
bitWidths = [32 8 6 5 4 3 2];   % bit widths (32 = full-precision baseline)
numEpochs = 15;
miniBatchSize = 128;
learnRate = 0.05;
momentum = 0.9;
numClasses = 10;
dataDir = './cifar10_data';

%% ---- 2. Data ----
[XTrain, YTrain, XTest, YTest] = loadCIFAR10(dataDir);

%% ---- 3. Q-SNR measurement (noise level per width) ----
qsnr = zeros(size(bitWidths));
for i = 1:numel(bitWidths)
    qsnr(i) = measureQSNR(bitWidths(i), 200000);
end
for i = 1:numel(bitWidths)
    if isinf(qsnr(i))
        fprintf('B=%2d  Q-SNR = Inf dB (full precision)\n', bitWidths(i));
    else
        fprintf('B=%2d  Q-SNR = %.2f dB\n', bitWidths(i), qsnr(i));
    end
end

%% ---- 4. Training ----
results = cell(1, numel(bitWidths));
for b = 1:numel(bitWidths)
    fprintf('\n===== Training %d-bit model =====\n', bitWidths(b));
    [net, hist] = trainQuantized(bitWidths(b), XTrain, YTrain, XTest, YTest, ...
        numEpochs, miniBatchSize, learnRate, momentum, numClasses);
    results{b}.net = net;
    results{b}.hist = hist;
end

%% ---- 5. Learning curves (train/test accuracy) ----
colors = lines(numel(bitWidths));
figure('Name', 'LearningCurves');
tiledlayout(1, 2);
nexttile; hold on; grid on;
for b = 1:numel(bitWidths)
    plot(results{b}.hist.trainAcc, 'Color', colors(b,:), 'LineWidth', 1.5);
end
xlabel('Epoch'); ylabel('Train accuracy');
title('Train accuracy trajectory'); legend(compose('%d-bit', bitWidths), 'Location', 'southeast');
nexttile; hold on; grid on;
for b = 1:numel(bitWidths)
    plot(results{b}.hist.testAcc, 'Color', colors(b,:), 'LineWidth', 1.5);
end
xlabel('Epoch'); ylabel('Test accuracy');
title('Test accuracy trajectory'); legend(compose('%d-bit', bitWidths), 'Location', 'southeast');
saveas(gcf, 'fig_learning_curves.png');

%% ---- 6. Generalization gap vs Q-SNR ----
gap = zeros(size(bitWidths));
for b = 1:numel(bitWidths)
    gap(b) = results{b}.hist.trainAcc(end) - results{b}.hist.testAcc(end);
end
plotQSNR = qsnr; plotQSNR(isinf(plotQSNR)) = 80;   % plot full precision at 80 dB

figure('Name', 'GapVsQSNR'); hold on; grid on;
plot(plotQSNR, gap, 'o-', 'LineWidth', 1.5, 'MarkerFaceColor', 'b');
for b = 1:numel(bitWidths)
    text(plotQSNR(b), gap(b) + 0.002, sprintf('%d-bit', bitWidths(b)), ...
        'HorizontalAlignment', 'center');
end
xlabel('Q-SNR (dB)'); ylabel('Generalization gap (train - test accuracy)');
title('Generalization gap vs Q-SNR (lower = better, revealing regularization)');
saveas(gcf, 'fig_gap_vs_qsnr.png');

%% ---- 7. Gradient variance vs Q-SNR ----
gradVar = zeros(size(bitWidths));
for b = 1:numel(bitWidths)
    gradVar(b) = var(results{b}.hist.gradNorm);
end
figure('Name', 'GradVarVsQSNR'); hold on; grid on;
plot(plotQSNR, gradVar, 'o-', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
for b = 1:numel(bitWidths)
    text(plotQSNR(b), gradVar(b)*1.02, sprintf('%d-bit', bitWidths(b)), ...
        'HorizontalAlignment', 'center');
end
xlabel('Q-SNR (dB)'); ylabel('Gradient norm variance');
title('Gradient-update variance vs Q-SNR (optimization stability)');
saveas(gcf, 'fig_gradvar_vs_qsnr.png');

%% ---- 8. Accuracy vs Q-SNR ----
figure('Name', 'AccVsQSNR'); hold on; grid on;
trainAcc = cellfun(@(r) r.hist.trainAcc(end), results);
testAcc = cellfun(@(r) r.hist.testAcc(end), results);
plot(plotQSNR, trainAcc, 's-', 'LineWidth', 1.5, 'DisplayName', 'Train accuracy');
plot(plotQSNR, testAcc, 'o-', 'LineWidth', 1.5, 'DisplayName', 'Test accuracy');
xlabel('Q-SNR (dB)'); ylabel('Accuracy');
title('Train/test accuracy vs Q-SNR'); legend('Location', 'southeast');
saveas(gcf, 'fig_acc_vs_qsnr.png');

%% ---- 9. Loss landscape (32-bit vs 4-bit, contourf) ----
idxHi = find(bitWidths == 32, 1);
idxLo = find(bitWidths == 4, 1);
[dlXL, TL] = sampleBatch(XTest, YTest, 1024, numClasses);
figure('Name', 'LossLandscape');
tiledlayout(1, 2);
for k = 1:2
    b = [idxHi idxLo];
    bb = b(k);
    net = results{bb}.net;
    net = quantizeNetWeights(net, bitWidths(bb));
    L = lossLandscape(net, dlXL, TL, 21);
    nexttile;
    contourf(linspace(-1,1,21), linspace(-1,1,21), L, 30);
    colorbar; xlabel('Direction 1'); ylabel('Direction 2');
    title(sprintf('%d-bit loss landscape', bitWidths(bb)));
end
saveas(gcf, 'fig_loss_landscape.png');

%% ---- 10. Sharpness vs Q-SNR ----
flat = zeros(size(bitWidths));
for b = 1:numel(bitWidths)
    net = results{b}.net;
    net = quantizeNetWeights(net, bitWidths(b));
    flat(b) = sharpness(net, dlXL, TL, 0.25, 20);
end
figure('Name', 'FlatnessVsQSNR'); hold on; grid on;
plot(plotQSNR, flat, 'o-', 'LineWidth', 1.5, 'MarkerFaceColor', [0 0.5 0]);
for b = 1:numel(bitWidths)
    text(plotQSNR(b), flat(b)*1.02, sprintf('%d-bit', bitWidths(b)), 'HorizontalAlignment', 'center');
end
xlabel('Q-SNR (dB)'); ylabel('Loss increase under perturbation (sharpness)');
title('Minimum sharpness vs Q-SNR (lower = flatter)');
saveas(gcf, 'fig_flatness_vs_qsnr.png');

%% ---- 11. t-SNE loss surface (32-bit vs 4-bit) ----
figure('Name', 'TSNE');
tiledlayout(1, 2);
for k = 1:2
    b = [idxHi idxLo];
    bb = b(k);
    net = results{bb}.net;
    net = quantizeNetWeights(net, bitWidths(bb));
    [Y2, losses] = tsneLossSurface(net, dlXL, TL, 250);
    nexttile;
    scatter(Y2(:,1), Y2(:,2), 14, losses, 'filled'); colorbar;
    xlabel('t-SNE 1'); ylabel('t-SNE 2');
    title(sprintf('%d-bit t-SNE loss surface', bitWidths(bb)));
end
saveas(gcf, 'fig_tsne.png');

fprintf('\n===== Experiment done =====\n');

%% ==================== Local functions ====================

function layers = buildSmallCNN(numBits)
% small CNN (CIFAR-10): 4 conv layers + GAP + linear; quant layer after each ReLU
layers = [
    imageInputLayer([32 32 3], 'Normalization', 'none', 'Name', 'input')
    convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    reluLayer('Name', 'relu1')
    fakeQuantLayer(numBits, 'Name', 'q1')
    convolution2dLayer(3, 32, 'Stride', 2, 'Padding', 'same', 'Name', 'conv2')
    batchNormalizationLayer('Name', 'bn2')
    reluLayer('Name', 'relu2')
    fakeQuantLayer(numBits, 'Name', 'q2')
    convolution2dLayer(3, 64, 'Stride', 2, 'Padding', 'same', 'Name', 'conv3')
    batchNormalizationLayer('Name', 'bn3')
    reluLayer('Name', 'relu3')
    fakeQuantLayer(numBits, 'Name', 'q3')
    convolution2dLayer(3, 128, 'Stride', 2, 'Padding', 'same', 'Name', 'conv4')
    batchNormalizationLayer('Name', 'bn4')
    reluLayer('Name', 'relu4')
    fakeQuantLayer(numBits, 'Name', 'q4')
    globalAveragePooling2dLayer('Name', 'gap')
    fullyConnectedLayer(10, 'Name', 'fc')
    ];
end

function [net, hist] = trainQuantized(numBits, XTrain, YTrain, XTest, YTest, ...
        numEpochs, miniBatchSize, learnRate, momentum, numClasses)
% custom training loop: quantize weights before each step (STE), record gradient norm
layers = buildSmallCNN(numBits);
net = dlnetwork(layers);

numObs = size(XTrain, 4);
numIterPerEpoch = floor(numObs / miniBatchSize);
velocity = [];

hist.trainLoss = zeros(1, numEpochs);
hist.trainAcc = zeros(1, numEpochs);
hist.testLoss = zeros(1, numEpochs);
hist.testAcc = zeros(1, numEpochs);
hist.gradNorm = [];

for epoch = 1:numEpochs
    idx = randperm(numObs);
    for iter = 1:numIterPerEpoch
        mbIdx = idx((iter-1)*miniBatchSize+1 : iter*miniBatchSize);
        dlX = dlarray(single(XTrain(:,:,:,mbIdx)), 'SSCB');
        T = oneHot(YTrain(mbIdx), numClasses);

        net = quantizeNetWeights(net, numBits);     % weight quantization (STE)

        [loss, grad] = dlfeval(@modelLoss, net, dlX, T);
        hist.gradNorm(end+1) = gradientNorm(grad);  % record gradient norm

        [net, velocity] = sgdmupdate(net, grad, velocity, learnRate, momentum);
    end
    [hist.trainLoss(epoch), hist.trainAcc(epoch)] = evaluateModel(net, XTrain, YTrain, ...
        numClasses, miniBatchSize, numBits, 5000);   % evaluate on a training subset
    [hist.testLoss(epoch), hist.testAcc(epoch)] = evaluateModel(net, XTest, YTest, ...
        numClasses, miniBatchSize, numBits, Inf);
    fprintf('  B=%2d epoch %2d/%d  trainAcc=%.4f  testAcc=%.4f\n', ...
        numBits, epoch, numEpochs, hist.trainAcc(epoch), hist.testAcc(epoch));
end
end

function [loss, grad] = modelLoss(net, dlX, T)
Y = forward(net, dlX);
loss = crossentropy(Y, T);
grad = dlgradient(loss, net.Learnables);
end

function [loss, acc] = evaluateModel(net, X, Y, numClasses, miniBatchSize, numBits, maxObs)
net = quantizeNetWeights(net, numBits);   % evaluate with the quantized model
numObs = size(X, 4);
if isfinite(maxObs)
    numObs = min(numObs, maxObs);
end
loss = 0; correct = 0; total = 0;
for i = 1:miniBatchSize:numObs
    idx = i:min(i+miniBatchSize-1, numObs);
    dlX = dlarray(single(X(:,:,:,idx)), 'SSCB');
    T = oneHot(Y(idx), numClasses);
    Ypred = forward(net, dlX);
    loss = loss + extractdata(crossentropy(Ypred, T)) * numel(idx);
    [~, pred] = max(extractdata(Ypred), [], 1);
    correct = correct + sum(pred == Y(idx)');
    total = total + numel(idx);
end
loss = loss / total;
acc = correct / total;
end

function net = quantizeNetWeights(net, numBits)
% quantize conv/linear weights (bias and BN stay full precision)
if numBits >= 32
    return;
end
for i = 1:height(net.Learnables)
    if net.Learnables.Parameter(i) == "Weights"
        net.Learnables.Value{i} = quantizeTensor(net.Learnables.Value{i}, numBits);
    end
end
end

function wq = quantizeTensor(w, numBits)
if numBits >= 32
    wq = w;
    return;
end
QMax = 2^(numBits - 1) - 1;
wd = extractdata(w);
scale = max(abs(wd(:))) / QMax;
if scale == 0
    scale = 1;
end
wq = dlarray(round(wd / scale) * scale, dims(w));
end

function T = oneHot(labels, numClasses)
T = zeros(numClasses, numel(labels), 'single');
idx = sub2ind(size(T), labels(:)', 1:numel(labels));
T(idx) = 1;
end

function nrm = gradientNorm(grad)
nrm = 0;
for i = 1:height(grad)
    nrm = nrm + sum(extractdata(grad.Value{i}).^2, 'all');
end
nrm = sqrt(nrm);
end

function qsnr = measureQSNR(numBits, n)
% Q-SNR = 10*log10( sum q^2 / sum (q_hat - q)^2 ), Gaussian signal (4-sigma loading)
if numBits >= 32
    qsnr = Inf;
    return;
end
q = randn(n, 1);
qh = quantizeTensor(dlarray(q), numBits);
qh = extractdata(qh);
qsnr = 10 * log10(sum(q.^2) / sum((qh - q).^2));
end

function L = lossLandscape(net, dlX, T, gridSize)
% loss along two random (layer-normalized) directions, for contourf
base = net.Learnables;
d1 = randomDirection(base);
d2 = randomDirection(base);
L = zeros(gridSize);
for i = 1:gridSize
    for j = 1:gridSize
        a1 = -1 + 2*(i-1)/(gridSize-1);
        a2 = -1 + 2*(j-1)/(gridSize-1);
        net.Learnables = perturb(base, d1, d2, a1, a2);
        L(i,j) = extractdata(crossentropy(forward(net, dlX), T));
    end
end
net.Learnables = base;
end

function f = sharpness(net, dlX, T, sigma, nsamp)
% sharpness: mean loss increase under random perturbations (smaller = flatter)
base = net.Learnables;
baseLoss = extractdata(crossentropy(forward(net, dlX), T));
inc = zeros(1, nsamp);
for k = 1:nsamp
    d = randomDirection(base);
    net.Learnables = perturb(base, d, d, sigma, 0);
    inc(k) = extractdata(crossentropy(forward(net, dlX), T)) - baseLoss;
end
net.Learnables = base;
f = mean(inc);
end

function [Y2, losses] = tsneLossSurface(net, dlX, T, nsamp)
% sample weight perturbations, PCA then t-SNE to 2D, colored by loss
base = net.Learnables;
W = []; losses = zeros(1, nsamp);
for k = 1:nsamp
    d = randomDirection(base);
    scale = 0.05 + 0.95*rand;
    lp = perturb(base, d, d, scale, 0);
    wvec = [];
    for i = 1:height(lp)
        wvec = [wvec; extractdata(lp.Value{i})(:)]; %#ok<AGROW>
    end
    W(:, k) = wvec; %#ok<AGROW>
    net.Learnables = lp;
    losses(k) = extractdata(crossentropy(forward(net, dlX), T));
end
net.Learnables = base;
[~, score] = pca(W', 'NumComponents', 30);
Y2 = tsne(score, 'NumDimensions', 2, 'Verbose', 0);
end

function d = randomDirection(learnables)
% per-parameter direction: Gaussian random, normalized to the same Frobenius norm
d = learnables;
for i = 1:height(d)
    w = learnables.Value{i};
    wd = extractdata(w);
    g = randn(size(wd), 'like', wd);
    g = g / (norm(g(:)) + eps) * norm(wd, 'fro');
    d.Value{i} = dlarray(g, dims(w));
end
end

function lp = perturb(base, d1, d2, a1, a2)
lp = base;
for i = 1:height(base)
    lp.Value{i} = base.Value{i} + a1*d1.Value{i} + a2*d2.Value{i};
end
end

function [dlX, T] = sampleBatch(X, Y, n, numClasses)
idx = randperm(size(X, 4), n);
dlX = dlarray(single(X(:,:,:,idx)), 'SSCB');
T = oneHot(Y(idx), numClasses);
end
