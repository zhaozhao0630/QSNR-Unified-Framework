%% 通信链路 + 量化器 端到端性能仿真 (Q-SNR 模型)
% 链路: QAM 发射机 -> DAC 量化 -> AWGN 信道 -> ADC 量化 -> QAM 接收机
clear; clc; close all;
rng(1);
addpath('utils');           % 找到 utils/ 下的 quantizer.m、calc_qsnr.m、adc_power.m
if ~exist('figures','dir')
    mkdir('figures');
end

%% ---- 1. 系统参数 ----
M        = 16;         % QAM 阶数
k        = log2(M);    % 每符号比特数
Rs       = 10e6;       % 符号率 (Baud)
fs       = 2 * Rs;     % 采样率 (Hz)
Nbits    = 1e6;        % BER 仿真总比特数
EbN0_dB  = 0:2:20;     % Eb/N0 扫描范围 (dB)
headroom = 1.2;        % 量化满量程相对星座峰值的余量
B_dac    = 8;          % 发射端 DAC 量化位数
B_adc    = 8;          % 接收端 ADC 量化位数

%% ---- 2. QAM 星座 ----
const = qammod((0:M-1).', M, 'UnitAveragePower', true);
peak = max(abs(real(const)));          % 星座峰值(实部)
Vmax_dac = peak * headroom;            % DAC 满量程
Vmax_adc = peak * headroom;            % ADC 满量程

% 理论 BER (无量化, Gray 编码) 作为参考
EsN0_dB = EbN0_dB + 10 * log10(k);
theo_ber = (4/k) * (1 - 1/sqrt(M)) * qfunc(sqrt(3*k/(M-1) * 10.^(EsN0_dB/10)));

% 量化器本征 Q-SNR 测试信号: 高斯信号, 4-sigma 加载
test_gauss = (Vmax_adc/4) * randn(1e5, 1);

%% ---- 3. 发射机 + DAC 量化 ----
bits = randi([0 1], Nbits, 1);
sym  = qammod(bits, M, 'InputType', 'bit', 'UnitAveragePower', true);
tx   = uniform_quantizer(sym, B_dac, Vmax_dac);

qsnr_dac = compute_qsnr(test_gauss, uniform_quantizer(test_gauss, B_dac, Vmax_dac));
fprintf('DAC 量化器本征 Q-SNR (B=%d): %.2f dB\n', B_dac, qsnr_dac);

%% ---- 4. BER 仿真: 不同 Eb/N0 与不同 ADC 位宽 ----
B_adc_vec = [4 6 8];                  % 对比不同 ADC 量化位数
ber = zeros(numel(B_adc_vec), numel(EbN0_dB));

for bi = 1:numel(B_adc_vec)
    for i = 1:numel(EbN0_dB)
        N0 = 1 / (k * 10^(EbN0_dB(i)/10));          % Es=1, N0 = Eb/(Eb/N0)
        noise = sqrt(N0/2) * (randn(size(tx)) + 1j*randn(size(tx)));
        rx = tx + noise;
        rq = uniform_quantizer(rx, B_adc_vec(bi), Vmax_adc);   % ADC 量化
        rx_bits = qamdemod(rq, M, 'OutputType', 'bit', 'UnitAveragePower', true);
        ber(bi, i) = sum(rx_bits ~= bits) / Nbits;
    end
end

%% ---- 5. 吞吐量 (基于帧结构与 ARQ) ----
Lframe = 1024;                          % 帧长 (bit)
FER = 1 - (1 - ber).^Lframe;            % 帧错误率
Rb  = Rs * k;                           % 原始比特率 (bps)
throughput = Rb * (1 - FER);            % 有效吞吐量 (选择性重传)

%% ---- 6. 功耗模型 ----
FOM_adc = 100e-15;     % ADC 品质因数 (J/conv-step)
FOM_dac = 50e-15;      % DAC 品质因数
P_rf    = 5e-3;        % 模拟/RF 前端功耗 (W)

P_adc = adc_power(B_adc, fs, FOM_adc);
P_dac = adc_power(B_dac, fs, FOM_dac);
P_tot = P_adc + P_dac + P_rf;
fprintf('P_adc=%.3f mW, P_dac=%.3f mW, P_rf=%.1f mW, P_tot=%.3f mW\n', ...
    P_adc*1e3, P_dac*1e3, P_rf*1e3, P_tot*1e3);

%% ---- 7. 帕累托前沿: Q-SNR vs 功耗 (扫描 ADC 位宽) ----
B_vec = 2:14;
QSNR_vec = zeros(size(B_vec));
Ptot_vec = zeros(size(B_vec));

for j = 1:numel(B_vec)
    B = B_vec(j);
    tq = uniform_quantizer(test_gauss, B, Vmax_adc);
    QSNR_vec(j) = compute_qsnr(test_gauss, tq);
    Ptot_vec(j) = adc_power(B, fs, FOM_adc) + adc_power(B, fs, FOM_dac) + P_rf;
end

% 帕累托前沿 (最小化功耗, 最大化 Q-SNR)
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

% 能效 (dB/mW) 与最优设计点
EE = QSNR_vec ./ (Ptot_vec*1e3);
[~, idx_opt] = max(EE);
B_opt = B_vec(idx_opt);

%% ---- 8. 绘图 ----
% (a) BER vs Eb/N0
figure('Name', 'BER vs Eb/N0', 'Position', [100 100 560 420]);
semilogy(EbN0_dB, theo_ber, 'k--', 'LineWidth', 1.5, 'DisplayName', '理论(无量化)'); hold on; grid on;
markers = {'o', 's', '^'};
for bi = 1:numel(B_adc_vec)
    semilogy(EbN0_dB, ber(bi, :), ['-' markers{bi}], 'LineWidth', 1.2, ...
        'DisplayName', sprintf('ADC B=%d bit', B_adc_vec(bi)));
end
xlabel('Eb/N0 (dB)'); ylabel('BER');
title(sprintf('%d-QAM 链路 BER (含 DAC/ADC 量化)', M));
legend('Location', 'southwest');

% (b) 有效吞吐量 vs Eb/N0
figure('Name', 'Throughput vs Eb/N0', 'Position', [700 100 560 420]);
for bi = 1:numel(B_adc_vec)
    plot(EbN0_dB, throughput(bi, :)/1e6, ['-' markers{bi}], 'LineWidth', 1.2, ...
        'DisplayName', sprintf('ADC B=%d bit', B_adc_vec(bi)));
    hold on;
end
grid on;
xlabel('Eb/N0 (dB)'); ylabel('有效吞吐量 (Mbps)');
title('有效吞吐量 vs Eb/N0 (帧长 1024 bit, 选择性重传)');
legend('Location', 'southeast');

% (c) Q-SNR vs 功耗 (帕累托前沿)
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
xlabel('总功耗 P_{tot} (mW)'); ylabel('Q-SNR (dB)');
title('帕累托前沿: Q-SNR vs 功耗');
legend({'设计点', '帕累托前沿', sprintf('能效最优 B=%d', B_opt)}, 'Location', 'southeast');

% (d) 能效 Q-SNR/功耗 vs ADC 位宽
figure('Name', 'Energy Efficiency', 'Position', [700 480 560 420]);
plot(B_vec, EE, '-o', 'LineWidth', 1.2); hold on; grid on;
plot(B_opt, EE(idx_opt), 'rp', 'MarkerSize', 14, 'MarkerFaceColor', 'r');
xlabel('ADC 量化位数 B'); ylabel('能效 Q-SNR/功耗 (dB/mW)');
title(sprintf('能效 vs 位宽 (最优 B=%d)', B_opt));
legend({'能效', '最优设计点'}, 'Location', 'best');

% 保存图片
saveas(figure(1), fullfile('figures','fig_ber.png'));
saveas(figure(2), fullfile('figures','fig_throughput.png'));
saveas(figure(3), fullfile('figures','fig_pareto.png'));
saveas(figure(4), fullfile('figures','fig_energy.png'));

fprintf('\n===== 仿真完成 =====\n');
fprintf('量化器本征 Q-SNR:  B=%d..%d -> %.1f..%.1f dB\n', ...
    B_vec(1), B_vec(end), QSNR_vec(1), QSNR_vec(end));
fprintf('帕累托最优位宽: %s\n', mat2str(B_vec(is_pareto)));
fprintf('能效最优设计点: B=%d, Q-SNR=%.1f dB, P_tot=%.2f mW, EE=%.3f dB/mW\n', ...
    B_opt, QSNR_vec(idx_opt), Ptot_vec(idx_opt)*1e3, EE(idx_opt));
