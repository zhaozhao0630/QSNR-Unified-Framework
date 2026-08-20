function qsnr_db = compute_qsnr(q, qhat)
% Q-SNR = 10*log10( sum|q|^2 / sum|qhat - q|^2 ) (dB)
num = sum(abs(q).^2);
den = sum(abs(qhat - q).^2);
qsnr_db = 10 * log10(num / den);
end
