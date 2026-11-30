
t_start = tic;

% ull system from CDplayer.mat
S = load('CDplayer.mat');  %load from directory
A = full(S.A);  B = full(S.B);  C = full(S.C);
n = size(A,1);
if isfield(S,'D')
    D = full(S.D);
else
    D = zeros(size(C,1), size(B,2));
end

% balanced realization from the truncation step
Rb = load('balanced_truncation_result.mat','Ab','Bb','Cb','hsv');
Ab = Rb.Ab;  Bb = Rb.Bb;  Cb = Rb.Cb;  hsv = Rb.hsv;

fprintf('=== Validating the reduction: does the reduced model behave like the full one? ===\n\n');

sys_full = ss(A, B, C, D);


% Candidate r values: Enns bound vs actual H-infinity error
% skiped this paer in the paper
r_candidates = [10, 20, 30, 40];

for r = r_candidates
    fprintf('--- r = %d ---\n', r);
    sys_r = ss(Ab(1:r,1:r), Bb(1:r,:), Cb(:,1:r), D);

    bound = 2*sum(hsv(r+1:end));
    fprintf('Theoretical error bound (Enns): ||G-Gr||_Hinf <= %.6e\n', bound);

    actual_err = norm(sys_full - sys_r, 'inf');
    fprintf('Actual H-infinity error:                %.6e\n', actual_err);
    fprintf('Bound satisfied? %s\n\n', string(actual_err <= bound));
end


% Chosen r for the plots

r_final = 20;
sys_reduced = ss(Ab(1:r_final,1:r_final), Bb(1:r_final,:), Cb(:,1:r_final), D);

fprintf('=== Detailed comparison for chosen r = %d ===\n\n', r_final);


% step response 
fig1 = figure('Position',[100 100 900 600]);
step(sys_full, 'b', sys_reduced, 'r--');
legend('Full model (n=120)', sprintf('Reduced model (r=%d)', r_final), ...
    'Location','best', 'FontWeight','bold', 'FontSize',14);
title('Step response: full vs. reduced model', ...
    'FontWeight','bold', 'FontSize',15);
grid on;

%Bold tick labels + axis (side) labels on every axes 
axs1 = findall(fig1,'Type','axes');
set(axs1, 'FontWeight','bold', 'FontSize',14);
for k = 1:numel(axs1)
    axs1(k).XLabel.FontWeight = 'bold'; axs1(k).XLabel.FontSize = 14;
    axs1(k).YLabel.FontWeight = 'bold'; axs1(k).YLabel.FontSize = 14;
    axs1(k).Title.FontWeight  = 'bold'; axs1(k).Title.FontSize  = 15;
end
set(findall(fig1,'Type','text'), 'FontWeight','bold', 'FontSize',14);

set(findall(fig1,'Type','line'), 'LineWidth', 2);

savefig(fig1, 'validation_step_response.fig');
fprintf('Saved validation_step_response.fig\n');

% Bode plot
fig2 = figure('Position',[100 100 900 600]);
w = logspace(-2, 4, 500);
bode(sys_full, 'b', sys_reduced, 'r--', w);
legend('Full model (n=120)', sprintf('Reduced model (r=%d)', r_final), ...
    'Location','best', 'FontWeight','bold', 'FontSize',14);
title('Frequency response: full vs. reduced model', ...
    'FontWeight','bold', 'FontSize',15);
grid on;

axs2 = findall(fig2,'Type','axes');
set(axs2, 'FontWeight','bold', 'FontSize',14);
for k = 1:numel(axs2)
    axs2(k).XLabel.FontWeight = 'bold'; axs2(k).XLabel.FontSize = 14;  % "Frequency (rad/s)"
    axs2(k).YLabel.FontWeight = 'bold'; axs2(k).YLabel.FontSize = 14;  % "Magnitude"/"Phase"
    axs2(k).Title.FontWeight  = 'bold'; axs2(k).Title.FontSize  = 13;
end
set(findall(fig2,'Type','text'), 'FontWeight','bold', 'FontSize',14);

set(findall(fig2,'Type','line'), 'LineWidth', 2);

savefig(fig2, 'validation_bode.fig');
fprintf('Saved validation_bode.fig\n');

err_final = norm(sys_full - sys_reduced, 'inf');
fprintf('\nFinal H-infinity error (r=%d): %.6e\n', r_final, err_final);
fprintf('Full model H-infinity norm (scale reference): %.6e\n', norm(sys_full,'inf'));
fprintf('Relative error: %.4f%%\n', 100*err_final/norm(sys_full,'inf'));

save('validation_result.mat', 'r_final', 'sys_full', 'sys_reduced');
fprintf('\nTotal time: %.2f s\n', toc(t_start));