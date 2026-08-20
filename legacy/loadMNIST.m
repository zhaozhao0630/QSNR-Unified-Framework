function [XTrain, YTrain, XTest, YTest] = loadMNIST(dataDir)
% Load MNIST handwritten digits (10 classes, 28x28)
% Output:
%   XTrain  [784 x 60000] single, in [0,1]
%   YTrain  [60000 x 1]   double, labels 1..10
%   XTest   [784 x 10000] single
%   YTest   [10000 x 1]   double
% If missing locally, download .gz from the Yann LeCun mirror and parse IDX binary format.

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
            fprintf('Downloading %s ...\n', name);
            websave(rawPath, url);
        end
        fprintf('Extracting %s ...\n', name);
        gunzip(rawPath, dataDir);
    end
end

XTr = readIdxImages(fullfile(dataDir, files{1, 1}));
YTr = readIdxLabels(fullfile(dataDir, files{2, 1}));
XTe = readIdxImages(fullfile(dataDir, files{3, 1}));
YTe = readIdxLabels(fullfile(dataDir, files{4, 1}));

% flatten to [784 x N]
XTrain = reshape(XTr, 28*28, size(XTr, 3));
XTest  = reshape(XTe, 28*28, size(XTe, 3));
YTrain = YTr;
YTest  = YTe;
end

function images = readIdxImages(fname)
% parse IDX image file (magic=2051), return [28 28 N] single in [0,1]
fid = fopen(fname, 'rb');
if fid < 0
    error('Cannot open file: %s', fname);
end
fread(fid, 1, 'int32', 0, 'b');          % magic number
nImages = fread(fid, 1, 'int32', 0, 'b');% number of images
nRows   = fread(fid, 1, 'int32', 0, 'b');% number of rows
nCols   = fread(fid, 1, 'int32', 0, 'b');% number of columns
data    = fread(fid, nImages*nRows*nCols, 'uint8');
fclose(fid);

images = reshape(data, nCols, nRows, nImages);
images = permute(images, [2 1 3]);
images = single(images) / 255;
end

function labels = readIdxLabels(fname)
% parse IDX label file (magic=2049), return [N 1] double, labels 1..10
fid = fopen(fname, 'rb');
if fid < 0
    error('Cannot open file: %s', fname);
end
fread(fid, 1, 'int32', 0, 'b');          % magic number
nLabels = fread(fid, 1, 'int32', 0, 'b');% number of labels
labels  = fread(fid, nLabels, 'uint8');
fclose(fid);
labels = double(labels) + 1;             % 0..9 -> 1..10
end
