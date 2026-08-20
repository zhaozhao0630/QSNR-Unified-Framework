function xq = uniform_quantizer(x, B, Vmax)
% 均匀中平(mid-rise)量化器, 满量程 [-Vmax, Vmax], B 位
% 输入 x 可为实数或复数(对实部/虚部分别量化)
if B <= 0 || isinf(B)
    xq = x;
    return;
end
L = 2^B;                    % 量化级数
delta = 2 * Vmax / L;       % 步长
q = @(v) quantize_real(v, Vmax, delta, L);
if isreal(x)
    xq = q(x);
else
    xq = q(real(x)) + 1j * q(imag(x));
end
end

function vq = quantize_real(v, Vmax, delta, L)
idx = floor((v + Vmax) / delta);       % 0 .. L-1
idx = max(0, min(L - 1, idx));         % 过载限幅
vq = -Vmax + (idx + 0.5) * delta;      % 重建电平
end
