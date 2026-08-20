classdef fakeQuantLayer < nnet.layer.Layer
    % Custom quantization layer: symmetric uniform quant in forward, STE in backward
    % Inserts quantization noise into backprop (quantization-aware training).
    properties
        NumBits (1,1) double = 8      % number of bits
        QMax (1,1) double = 127       % max quant level = 2^(B-1)-1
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
            % forward: per-tensor symmetric quantization (x -> round(x/scale)*scale)
            Z = quantizeActivation(X, layer.NumBits, layer.QMax);
        end

        function [dLdX] = backward(layer, X, Z, dLdZ, memory)
            % backward: straight-through estimator (STE), gradient passed unchanged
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
