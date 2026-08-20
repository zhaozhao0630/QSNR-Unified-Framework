classdef fakeQuantLayer < nnet.layer.Layer
    % 自定义量化层: 前向做均匀对称量化, 反向用直通估计器 (STE)
    % 用于在反向传播中插入量化噪声 (量化感知训练 QAT)
    properties
        NumBits (1,1) double = 8      % 量化位数
        QMax (1,1) double = 127       % 最大量化电平 = 2^(B-1)-1
    end

    methods
        function layer = fakeQuantLayer(numBits, nameArgs)
            arguments
                numBits (1,1) double = 8
                nameArgs.Name = ""
            end
            layer.NumBits = numBits;
            layer.QMax = 2^(numBits - 1) - 1;
            if nameArgs.Name ~= ""
                layer.Name = nameArgs.Name;
            end
        end

        function Z = predict(layer, X)
            % 前向: 动态每张量对称量化 (x -> round(x/scale)*scale)
            Z = quantizeActivation(X, layer.NumBits, layer.QMax);
        end

        function [dLdX] = backward(layer, X, Z, dLdZ, memory)
            % 反向: 直通估计器 (STE), 梯度原样回传
            dLdX = dLdZ;
        end
    end
end

function Z = quantizeActivation(X, numBits, QMax)
    if numBits >= 32
        Z = X;
        return;
    end
    xd = extractdata(X);
    scale = max(abs(xd(:))) / QMax;
    if scale == 0
        scale = 1;
    end
    Z = dlarray(round(xd / scale) * scale, dims(X));
end
