function qsnr_db = compute_qsnr(q, qhat)
% 计算 Q-SNR = 10*lg( sum|qi|^2 / sum|qi_hat - qi|^2 )  (dB)
num = sum(abs(q).^2);
den = sum(abs(qhat - q).^2);
qsnr_db = 10 * log10(num / den);
end
