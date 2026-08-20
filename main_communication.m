%% Communication link + quantizer end-to-end simulation (Q-SNR model)
% Link: QAM TX -> DAC quantization -> AWGN -> ADC quantization -> QAM RX
clear; clc; close all;
rng(1);
addpath('utils');           % locate quantizer.m, calc_qsnr.m, adc_power.m in utils/
if ~exist('figures','dir')
    mkdir('figures');
end

%% ---- 1. System parameters ----
M        = 16;         % QAM order
k        = log2(M);    % bits per symbol
Rs       = 10e6;       % symbol rate (Baud)
fs       = 2 * Rs;     % sample rate (Hz)
Nbits    = 1e6;        % total bits in BER simulation
EbN0_dB  = 0:2:20;     % Eb/N0 sweep range (dB)
headroom = 1.2;        % quantizer full-scale headroom over constellation peak
B_dac    = 8;          % TX DAC resolution (bits)
B_adc    = 8;          % RX ADC resolution (bits)

%% ---- 2. QAM constellation ----
const = qammod((0:M-1).', M, 'UnitAveragePower', true);
peak = max(abs(real(const)));          % constellation peak (real part)
Vmax_dac = peak * headroom;            % DAC full scale
Vmax_adc = peak * headroom;            % ADC full scale

% theoretical BER (no quantization, Gray coding) as reference
EsN0_dB = EbN0_dB + 10 * log10(k);
theo_ber = (4/k) * (1 - 1/sqrt(M)) * qfunc(sqrt(3*k/(M-1) * 10.^(EsN0_dB/10)));

% intrinsic Q-SNR test signal: Gaussian, 4-sigma loading
test_gauss = (Vmax_adc/4) * randn(1e5, 1);

%% ---- 3. Transmitter + DAC quantization ----
bits = randi([0 1], Nbits, 1);
sym  = qammod(bits, M, 'InputType', 'bit', 'UnitAveragePower', true);
tx   = uniform_quantizer(sym, B_dac, Vmax_dac);

qsnr_dac = compute_qsnr(test_gauss, uniform_quantizer(test_gauss, B_dac, Vmax_dac));
fprintf('DAC intrinsic Q-SNR (B=%d): %.2f dB\n', B_dac, qsnr_dac);

%% ---- 4. BER simulation: different Eb/N0 and ADC widths ----
B_adc_vec = [4 6 8];                  % compare different ADC resolutions
ber = zeros(numel(B_adc_vec), numel(EbN0_dB));

for bi = 1:numel(B_adc_vec)
    for i = 1:numel(EbN0_dB)
        N0 = 1 / (k * 10^(EbN0_dB(i)/10));          % Es=1, N0 = Eb/(Eb/N0)
        noise = sqrt(N0/2) * (randn(size(tx)) + 1j*randn(size(tx)));
        rx = tx + noise;
        rq = uniform_quantizer(rx, B_adc_vec(bi), Vmax_adc);   % ADC quantization
        rx_bits = qamdemod(rq, M, 'OutputType', 'bit', 'UnitAveragePower', true);
        ber(bi, i) = sum(rx_bits ~= bits) / Nbits;
    end
end

%% ---- 5. Throughput (frame structure + ARQ) ----
Lframe = 1024;                          % frame length (bits)
FER = 1 - (1 - ber).^Lframe;            % frame error rate
Rb  = Rs * k;                           % raw bit rate (bps)
throughput = Rb * (1 - FER);            % effective throughput (selective repeat)

%% ---- 6. Power model ----
FOM_adc = 100e-15;     % ADC figure of merit (J/conv-step)
FOM_dac = 50e-15;      % DAC figure of merit
P_rf    = 5e-3;        % analog/RF front-end power (W)

P_adc = adc_power(B_adc, fs, FOM_adc);
P_dac = adc_power(B_dac, fs, FOM_dac);
P_tot = P_adc + P_dac + P_rf;
fprintf('P_adc=%.3f mW, P_dac=%.3f mW, P_rf=%.1f mW, P_tot=%.3f mW\n', ...
    P_adc*1e3, P_dac*1e3, P_rf*1e3, P_tot*1e3);

%% ---- 7. Pareto front: Q-SNR vs power (sweep ADC width) ----
B_vec = 2:14;
QSNR_vec = zeros(size(B_vec));
Ptot_vec = zeros(size(B_vec));

for j = 1:numel(B_vec)
    B = B_vec(j);
    tq = uniform_quantizer(test_gauss, B, Vmax_adc);
    QSNR_vec(j) = compute_qsnr(test_gauss, tq);
    Ptot_vec(j) = adc_power(B, fs, FOM_adc) + adc_power(B, fs, FOM_dac) + P_rf;
end

% Pareto front (minimize power, maximize Q-SNR)
is_pareto = true(size(B_vec));
for i = 1:numel(B_vec)
    for j = 1:numel(B_vec)
        if i ~= j && Ptot_vec(j) <= Ptot_vec(i) && QSNR_vec(j) >= QSNR_vec(i) ...
           && (Ptot_vec(j) < Ptot_vec(i) || QSNR_vec(j) > QSNR_vec(i))
            is_pareto(i) = false;
            break;
        end
    end
end

% energy efficiency (dB/mW) and optimal design point
EE = QSNR_vec ./ (Ptot_vec*1e3);
[~, idx_opt] = max(EE);
B_opt = B_vec(idx_opt);

%% ---- 8. Plotting ----
% (a) BER vs Eb/N0
figure('Name', 'BER vs Eb/N0', 'Position', [100 100 560 420]);
semilogy(EbN0_dB, theo_ber, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Theory (no quant)'); hold on; grid on;
markers = {'o', 's', '^'};
for bi = 1:numel(B_adc_vec)
    semilogy(EbN0_dB, ber(bi, :), ['-' markers{bi}], 'LineWidth', 1.2, ...
        'DisplayName', sprintf('ADC B=%d bit', B_adc_vec(bi)));
end
xlabel('Eb/N0 (dB)'); ylabel('BER');
title(sprintf('%d-QAM BER with DAC/ADC quantization', M));
legend('Location', 'southwest');

% (b) effective throughput vs Eb/N0
figure('Name', 'Throughput vs Eb/N0', 'Position', [700 100 560 420]);
for bi = 1:numel(B_adc_vec)
    plot(EbN0_dB, throughput(bi, :)/1e6, ['-' markers{bi}], 'LineWidth', 1.2, ...
        'DisplayName', sprintf('ADC B=%d bit', B_adc_vec(bi)));
    hold on;
end
grid on;
xlabel('Eb/N0 (dB)'); ylabel('Effective throughput (Mbps)');
title('Effective throughput vs Eb/N0 (frame 1024 bit, selective repeat)');
legend('Location', 'southeast');

% (c) Q-SNR vs power (Pareto front)
figure('Name', 'Pareto: Q-SNR vs Power', 'Position', [400 480 560 420]);
plot(Ptot_vec*1e3, QSNR_vec, 'bo', 'MarkerFaceColor', 'b'); hold on; grid on;
plot(Ptot_vec(is_pareto)*1e3, QSNR_vec(is_pareto), 'r-s', 'LineWidth', 1.5, ...
    'MarkerFaceColor', 'r');
plot(Ptot_vec(idx_opt)*1e3, QSNR_vec(idx_opt), 'gp', 'MarkerSize', 14, ...
    'MarkerFaceColor', 'g');
for j = 1:numel(B_vec)
    text(Ptot_vec(j)*1e3, QSNR_vec(j)+0.8, sprintf('B=%d', B_vec(j)), ...
        'HorizontalAlignment', 'center', 'FontSize', 8);
end
xlabel('Total power P_{tot} (mW)'); ylabel('Q-SNR (dB)');
title('Pareto front: Q-SNR vs power');
legend({'Design points', 'Pareto front', sprintf('Energy-optimal B=%d', B_opt)}, 'Location', 'southeast');

% (d) energy efficiency Q-SNR/power vs ADC width
figure('Name', 'Energy Efficiency', 'Position', [700 480 560 420]);
plot(B_vec, EE, '-o', 'LineWidth', 1.2); hold on; grid on;
plot(B_opt, EE(idx_opt), 'rp', 'MarkerSize', 14, 'MarkerFaceColor', 'r');
xlabel('ADC resolution B (bits)'); ylabel('Energy efficiency Q-SNR/power (dB/mW)');
title(sprintf('Energy efficiency vs resolution (optimal B=%d)', B_opt));
legend({'Energy efficiency', 'Optimal point'}, 'Location', 'best');

% save figures
saveas(figure(1), fullfile('figures','fig_ber.png'));
saveas(figure(2), fullfile('figures','fig_throughput.png'));
saveas(figure(3), fullfile('figures','fig_pareto.png'));
saveas(figure(4), fullfile('figures','fig_energy.png'));

fprintf('\n===== Simulation done =====\n');
fprintf('Intrinsic Q-SNR:  B=%d..%d -> %.1f..%.1f dB\n', ...
    B_vec(1), B_vec(end), QSNR_vec(1), QSNR_vec(end));
fprintf('Pareto-optimal widths: %s\n', mat2str(B_vec(is_pareto)));
fprintf('Energy-optimal design: B=%d, Q-SNR=%.1f dB, P_tot=%.2f mW, EE=%.3f dB/mW\n', ...
    B_opt, QSNR_vec(idx_opt), Ptot_vec(idx_opt)*1e3, EE(idx_opt));
