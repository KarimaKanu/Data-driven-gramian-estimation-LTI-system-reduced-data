% n5_gramian_example.m
clear; clc; rng(42);

A   = [-6,  1, -2,  1,  0;
        1, -5,  1, -1,  1;
       -1,  2, -7,  0,  1;
        2, -1,  1, -6, -1;
        0,  1, -2,  1, -5];
B   = [1; -1; 2; 0; 1];
n   = size(A,1);
BBT = B*B';
q   = 3*n*(n+1)/2;
nv  = n*(n+1)/2;

fprintf('n=%d  nv=%d  q=%d\n\n', n, nv, q);

% True Gramian (validation only)
G_true = lyap(A, BBT);
fprintf('True G(inf):\n'); disp(G_true);

% Time horizon
maxRe = max(abs(real(eig(A))));
h     = 2 / maxRe;
fprintf('h = %.6f\n\n', h);


%  X1 = n x n (first n segments only)

E0 = [
  1.7495, -0.2861, -0.4846, -2.6533, -0.0083;
 -1.1195,  0.7368,  1.5746, -0.0311, -0.6834;
 -0.2044, -0.4865, -0.1858, -0.3805,  0.0890;
 -1.0616,  0.2173,  0.1178, -1.6841, -1.1858;
 -1.5775,  1.3109, -0.7929, -0.0717,  2.1567
];

fprintf('cond(E0) = %.4f\n', cond(E0));
fprintf('rank(E0) = %d  (need %d)\n\n', rank(E0), n);


% X2 = E(h) EXACTLY from simulation
% In real experiment: measure x at t=h
% A used here for simulation only

eAh  = expm(A*h);
eATh = expm(A'*h);
E_h  = eAh * E0;   % exact endpoint — no digitization error


%  M = e^{Ah} from n data

M = E_h / E0;

fprintf('||M - expm(A*h)||/||expm(A*h)|| = %.2e\n\n', ...
        norm(M - eAh,'fro') / norm(eAh,'fro'));


% W via Lyapunov
% AW + WA^T = M*BBT*M' - BBT
% Uses M (not A) on the right hand side —
% so W is recovered from data via M

RHS_W = M * BBT * M' - BBT;    % uses M not A directly
W     = lyap(A, -RHS_W);       % lyap still needs A structure
                                % but RHS comes from data

% Validation
W_true = lyap(A, BBT*0 - RHS_W);  % same thing
fprintf('||W||_F = %.4e\n\n', norm(W,'fro'));


%  GENERATE RANDOM x_i1 for
% segments i = n+1 to q
% Only x_i1 works, no trajectories

n_extra  = q - n;
X1_extra = randn(n, n_extra) ;

% All initial conditions stacked
X1_all = [E0, X1_extra];   % n x q

fprintf('X1_all: %dx%d  (first %d from data, next %d random)\n\n', ...
        size(X1_all,1), size(X1_all,2), n, n_extra);


%  D2 and d2
% D2 row i = lvec(M^T x_i1) - lvec(x_i1)
% d2(i)    = -x_i1^T W x_i1

mask             = triu(true(n));
[rowIdx, colIdx] = find(mask);
isDiag           = (rowIdx == colIdx);

Z0 = X1_all;
Zh = M' * X1_all;

L0 = local_lvec_batch(Z0, rowIdx, colIdx, isDiag);
Lh = local_lvec_batch(Zh, rowIdx, colIdx, isDiag);
D2 = (Lh - L0)';

WX1 = W * X1_all;
d2  = -sum(X1_all .* WX1, 1)';

fprintf('rank(D2) = %d  (need %d)\n\n', rank(D2), nv);

%solving
rvec_X = D2 \ d2;

X_est        = zeros(n,n);
lin_u        = sub2ind([n n], rowIdx, colIdx);
lin_l        = sub2ind([n n], colIdx, rowIdx);
X_est(lin_u) = rvec_X;
X_est(lin_l) = rvec_X;

fprintf('Estimated G(inf):\n'); disp(X_est);
fprintf('True      G(inf):\n'); disp(G_true);

rel_err = norm(X_est - G_true,'fro') / norm(G_true,'fro');
fprintf('Relative error: %.4e\n\n', rel_err);

%skipped heatmap
all_vals   = [G_true(:); X_est(:)];
clim_range = [min(all_vals), max(all_vals)];

fig = figure('Position',[100 100 1150 420]);

subplot(1,3,1);
imagesc(X_est, clim_range);
axis square; colormap(gca,'turbo'); colorbar;
xlabel('$j$','Interpreter','latex','FontSize',12);
ylabel('$i$','Interpreter','latex','FontSize',12);
title('Data-driven $\hat{G}_c(\infty)$',...
      'Interpreter','latex','FontSize',12);
xticks(1:n); yticks(1:n);

subplot(1,3,2);
imagesc(G_true, clim_range);
axis square; colormap(gca,'turbo'); colorbar;
xlabel('$j$','Interpreter','latex','FontSize',12);
ylabel('$i$','Interpreter','latex','FontSize',12);
title('True $G_c(\infty)$',...
      'Interpreter','latex','FontSize',12);
xticks(1:n); yticks(1:n);

subplot(1,3,3);
E_mat = abs(X_est - G_true);
imagesc(E_mat);
axis square; colormap(gca,'hot'); colorbar;
xlabel('$j$','Interpreter','latex','FontSize',12);
ylabel('$i$','Interpreter','latex','FontSize',12);
title(sprintf('$|\\hat{G}_c - G_{c,{\\rm true}}|$, max=%.2e',...
      max(E_mat(:))),'Interpreter','latex','FontSize',12);
xticks(1:n); yticks(1:n);

sgtitle(sprintf(['5-state: controllability Gramian' ...
                 '   |   rel. error = %.2e'], rel_err), ...
        'FontSize',13,'FontWeight','normal');

print(fig,'n5_ctrl_gramian_heatmap','-dpng','-r300');
fprintf('Saved n5_ctrl_gramian_heatmap.png\n');

%lvec rvec 
function L = local_lvec_batch(Z, rowIdx, colIdx, isDiag)
    L            = Z(rowIdx,:) .* Z(colIdx,:);
    L(~isDiag,:) = 2 * L(~isDiag,:);
end