function P = adc_power(B, fs, FOM)
% ADC/DAC power model: P = FOM * fs * 2^B
%   B   : resolution (bits)
%   fs  : sample rate (Hz)
%   FOM : figure of merit (J/conv-step), typically 1e-15..100e-15
P = FOM * fs * 2^B;
end
