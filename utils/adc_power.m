function P = adc_power(B, fs, FOM)
% ADC/DAC 功耗模型: P = FOM * fs * 2^B
%   B   : 量化位数
%   fs  : 采样率 (Hz)
%   FOM : 品质因数 (J/conv-step), 典型 1e-15 ~ 100e-15
P = FOM * fs * 2^B;
end
