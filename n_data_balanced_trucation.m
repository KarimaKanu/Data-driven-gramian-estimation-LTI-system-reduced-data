t_start = tic;

% load system matrices
S = load('CDplayer.mat','A','B','C');
A = full(S.A);  B = full(S.B);  C = full(S.C);
n = size(A,1);

% load data-driven Gramians 
Rc = load('controllability_result.mat','X_est');
Ro = load('observability_and_max_result.mat','Wo_est');
Wc = Rc.X_est;
Wo = Ro.Wo_est;

% enforce exact symmetry (the estimates are symmetric up to rounding)
Wc = (Wc + Wc')/2;
Wo = (Wo + Wo')/2;

fprintf('=== Balanced Truncation (square-root algorithm) ===\n\n');
fprintf('System size: n = %d states, %d input(s), %d output(s)\n\n', ...
        n, size(B,2), size(C,1));
fprintf('min eig(Wc) = %.3e, min eig(Wo) = %.3e\n\n', min(eig(Wc)), min(eig(Wo)));


% Cholesky factors (lower): Wc = R*R', Wo = L*L'
% tiny regularization: data-driven Gramians can have slightly negative
% or ~0 eigenvalues, where chol would fail
reg = 1e-10 * max(max(abs(Wc(:))), max(abs(Wo(:))));
R = chol(Wc + reg*eye(n), 'lower');
L = chol(Wo + reg*eye(n), 'lower');


% SVD of L'*R -> Hankel singular values

[U, Sigma, V] = svd(L' * R);
hsv = diag(Sigma);

fprintf('Top 10 Hankel singular values:\n');
fprintf('%e\n', hsv(1:min(21,n))');
fprintf('Bottom 5 Hankel singular values:\n');
disp(hsv(end-4:end)');


% Balancing transformation
Sigma_sqrt_inv = diag(1./sqrt(hsv));
T    = R * V * Sigma_sqrt_inv;
Tinv = Sigma_sqrt_inv * U' * L';
fprintf('\ncond(T) = %.4e\n\n', cond(T));

Ab = Tinv * A * T;
Bb = Tinv * B;
Cb = C * T;

% sanity check (validation only)
Wc_balanced = lyap(Ab, Bb*Bb');
fprintf('max|diag(Wc_balanced) - hsv| = %.4e\n\n', ...
        max(abs(diag(Wc_balanced) - hsv)));


% Truncating
r = 20;      
Ar = Ab(1:r, 1:r);
Br = Bb(1:r, :);
Cr = Cb(:, 1:r);

fprintf('Reduced model: %d states (down from %d)\n', r, n);
fprintf('Retained %.6f%% of total Hankel singular value "energy"\n\n', ...
        100*sum(hsv(1:r))/sum(hsv));


% Plot hankel singular value
fig = figure('Position',[100 100 800 500]);
semilogy(1:n, hsv, 'o-', 'LineWidth',1.3, 'MarkerSize',4);
hold on;
xline(r, '--r', sprintf('chosen r=%d',r), 'LineWidth',1.2);
xlabel('state index (balanced order)');
ylabel('Hankel singular value (log scale)');
title('Hankel singular values -- where to truncate');
grid on;
hold off;
savefig(fig, 'hankel_singular_values.fig');

save('balanced_truncation_result.mat', 'Ab','Bb','Cb','T','Tinv','hsv','Ar','Br','Cr','r');
fprintf('Saved balanced_truncation_result.mat and hankel_singular_values.fig\n');
fprintf('Total time: %.2f s\n', toc(t_start));