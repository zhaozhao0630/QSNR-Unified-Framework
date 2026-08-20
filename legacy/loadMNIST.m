function [XTrain, YTrain, XTest, YTest] = loadMNIST(dataDir)
% 加载 MNIST 手写数字数据集 (10 类, 28x28)
% 输出:
%   XTrain  [784 x 60000] single, 取值范围 [0,1]
%   YTrain  [60000 x 1]   double, 标签 1..10
%   XTest   [784 x 10000] single
%   YTest   [10000 x 1]   double
% 若本地不存在, 从 Yann LeCun 官方镜像下载 .gz 并解析 IDX 二进制格式。

files = {
    'train-images-idx3-ubyte', 'https://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz';
    'train-labels-idx1-ubyte', 'https://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz';
    't10k-images-idx3-ubyte',  'https://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz';
    't10k-labels-idx1-ubyte',  'https://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz';
};

if ~exist(dataDir, 'dir')
    mkdir(dataDir);
end

for i = 1:size(files, 1)
    name    = files{i, 1};
    url     = files{i, 2};
    rawPath = fullfile(dataDir, [name '.gz']);
    outPath = fullfile(dataDir, name);
    if ~exist(outPath, 'file')
        if ~exist(rawPath, 'file')
            fprintf('下载 %s ...\n', name);
            websave(rawPath, url);
        end
        fprintf('解压 %s ...\n', name);
        gunzip(rawPath, dataDir);
    end
end

XTr = readIdxImages(fullfile(dataDir, files{1, 1}));
YTr = readIdxLabels(fullfile(dataDir, files{2, 1}));
XTe = readIdxImages(fullfile(dataDir, files{3, 1}));
YTe = readIdxLabels(fullfile(dataDir, files{4, 1}));

% 展平成 [784 x N]
XTrain = reshape(XTr, 28*28, size(XTr, 3));
XTest  = reshape(XTe, 28*28, size(XTe, 3));
YTrain = YTr;
YTest  = YTe;
end

function images = readIdxImages(fname)
% 解析 IDX 图像文件 (magic=2051), 返回 [28 28 N] single in [0,1]
fid = fopen(fname, 'rb');
if fid < 0
    error('无法打开文件: %s', fname);
end
fread(fid, 1, 'int32', 0, 'b');          % magic number
nImages = fread(fid, 1, 'int32', 0, 'b');% 图像数量
nRows   = fread(fid, 1, 'int32', 0, 'b');% 行数
nCols   = fread(fid, 1, 'int32', 0, 'b');% 列数
data    = fread(fid, nImages*nRows*nCols, 'uint8');
fclose(fid);

images = reshape(data, nCols, nRows, nImages);
images = permute(images, [2 1 3]);
images = single(images) / 255;
end

function labels = readIdxLabels(fname)
% 解析 IDX 标签文件 (magic=2049), 返回 [N 1] double, 标签 1..10
fid = fopen(fname, 'rb');
if fid < 0
    error('无法打开文件: %s', fname);
end
fread(fid, 1, 'int32', 0, 'b');          % magic number
nLabels = fread(fid, 1, 'int32', 0, 'b');% 标签数量
labels  = fread(fid, nLabels, 'uint8');
fclose(fid);
labels = double(labels) + 1;             % 0..9 -> 1..10
end
