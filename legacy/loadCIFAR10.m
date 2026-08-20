function [XTrain, YTrain, XTest, YTest] = loadCIFAR10(dataDir)
% 加载 CIFAR-10 (若不存在则从 MathWorks 镜像下载)
% 输出: XTrain [32 32 3 50000] single in [0,1], YTrain 50000x1 (标签 1..10)
url = 'https://www.mathworks.com/supportfiles/nnet/data/cifar-10-batches-mat.zip';
zipPath = fullfile(dataDir, 'cifar-10-batches-mat.zip');
matDir = fullfile(dataDir, 'cifar-10-batches-mat');

if ~exist(matDir, 'dir')
    if ~exist(dataDir, 'dir')
        mkdir(dataDir);
    end
    if ~exist(zipPath, 'file')
        fprintf('下载 CIFAR-10 (MathWorks 镜像)...\n');
        websave(zipPath, url);
    end
    fprintf('解压中...\n');
    unzip(zipPath, dataDir);
end

XTrain = [];
YTrain = [];
for i = 1:5
    S = load(fullfile(matDir, sprintf('data_batch_%d.mat', i)));
    XTrain = cat(4, XTrain, reshape(S.data', 32, 32, 3, []));
    YTrain = [YTrain; double(S.labels(:)) + 1];
end
S = load(fullfile(matDir, 'test_batch.mat'));
XTest = reshape(S.data', 32, 32, 3, []);
YTest = double(S.labels(:)) + 1;

XTrain = single(XTrain) / 255;
XTest = single(XTest) / 255;
end
