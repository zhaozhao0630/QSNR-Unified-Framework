rng('shuffle');
data = rand(1, 100);
plot(data);
grid on;
xlabel('Index');
ylabel('Value');
title('100 Random Numbers');
saveas(gcf, 'plot.png');
