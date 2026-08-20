function xq = uniform_quantizer(x, B, Vmax)
% Uniform mid-rise quantizer, full-scale [-Vmax, Vmax], B bits
% x may be real or complex (real/imag parts quantized independently)
if B <= 0 || isinf(B)
    xq = x;
    return;
end
L = 2^B;                    % number of levels
delta = 2 * Vmax / L;       % step size
q = @(v) quantize_real(v, Vmax, delta, L);
if isreal(x)
    xq = q(x);
else
    xq = q(real(x)) + 1j * q(imag(x));
end
end

function vq = quantize_real(v, Vmax, delta, L)
idx = floor((v + Vmax) / delta);       % 0 .. L-1
idx = max(0, min(L - 1, idx));         % clip to valid range (overload)
vq = -Vmax + (idx + 0.5) * delta;      % reconstruction level
end
