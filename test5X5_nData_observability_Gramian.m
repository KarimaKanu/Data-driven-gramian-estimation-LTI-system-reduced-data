
clear; clc;
rng(42);

A = [-6,  1, -2,  1,  0;
      1, -5,  1, -1,  1;
     -1,  2, -7,  0,  1;
      2, -1,  1, -6, -1;
      0,  1, -2,  1, -5];

B = [1; -1; 2; 0; 1];
C = [1,  0,  1,  0, -1;
     0,  1,  0, -1,  0];   % 2x5 output matrix

n   = size(A,1);
p   = size(C,1);
q   = n*(n+1)/2;
nv  = n*(n+1)/2;
CTC = C'*C;

fprintf('n=%d  p=%d  q=%d\n\n', n, p, q);

% True observability Gramian (validation only)
Wo_true = lyap(A', CTC);
fprintf('True Wo(inf):\n'); disp(Wo_true);

% Time horizon
maxRe = max(abs(real(eig(A))));
h     = 2 / maxRe;
fprintf('h = %.6f\n\n', h);


% CONTROLLABILITY PART: recover M = e^{Ah} from data
E0 = [
  1.7495, -0.2861, -0.4846, -2.6533, -0.0083;
 -1.1195,  0.7368,  1.5746, -0.0311, -0.6834;
 -0.2044, -0.4865, -0.1858, -0.3805,  0.0890;
 -1.0616,  0.2173,  0.1178, -1.6841, -1.1858;
 -1.5775,  1.3109, -0.7929, -0.0717,  2.1567
];

fprintf('cond(E0) = %.4f\n', cond(E0));
fprintf('rank(E0) = %d  (need %d)\n\n', rank(E0), n);

eAh  = expm(A*h);          % used only to simulate the experiment
eATh = expm(A'*h);         % used only for the Lyapunov cross-check of Phi_C
E_h  = eAh * E0;           % measured endpoints x(h) of the n experiments

M = E_h / E0;              % data-driven state-transition matrix e^{Ah} from n data

fprintf('||M - expm(A*h)||/||expm(A*h)|| = %.2e\n\n', ...
        norm(M - eAh,'fro') / norm(eAh,'fro'));


% observability
% X1: random initial conditions of each segment
X1 = randn(n, q);
[Q_orth, ~] = qr(randn(n,n));
X1(:,1:n)   = Q_orth * diag(1 + 2*rand(n,1));

% X2 = x(h) obtained with M (no A)
X2 = M * X1;

fprintf('X1 size: %dx%d\n', size(X1));
fprintf('X2 size: %dx%d\n\n', size(X2));


% STEP 1: BUILD D1
mask             = triu(true(n));
[rowIdx, colIdx] = find(mask);
isDiag           = (rowIdx == colIdx);

L1 = local_lvec_batch(X1, rowIdx, colIdx, isDiag);  % nv x q
L2 = local_lvec_batch(X2, rowIdx, colIdx, isDiag);  % nv x q
D1 = (L2 - L1)';                                     % q x nv

fprintf('rank(D1) = %d  (need %d)\n\n', rank(D1), nv);

RHS_PhiC = eATh * CTC * eAh - CTC;
Phi_C    = lyap(A', -RHS_PhiC);
fprintf('||Phi_C||_F = %.4e\n\n', norm(Phi_C,'fro'));

K         = 2000;
tgrid     = linspace(0, h, K+1);
PhiC_quad = zeros(n,n);
for k = 1:K+1
    eAtk        = expm(A*tgrid(k));
    integrand_k = eAtk' * CTC * eAtk;
    if k==1 || k==K+1
        w = 0.5;
    else
        w = 1.0;
    end
    PhiC_quad = PhiC_quad + w * integrand_k * (h/K);
end

rel_diff_PhiC = norm(PhiC_quad - Phi_C,'fro') / norm(Phi_C,'fro');
fprintf('Phi_C quadrature vs lyap relative diff: %.4e\n\n', rel_diff_PhiC);

PhiC_X1 = PhiC_quad * X1;
d1      = -sum(X1 .* PhiC_X1, 1)';

fprintf('||d1|| = %.4e\n\n', norm(d1));


% solve D1 * rvec(Wo) = d1
rvec_Wo = D1 \ d1;

Wo_est        = zeros(n,n);
lin_u         = sub2ind([n n], rowIdx, colIdx);
lin_l         = sub2ind([n n], colIdx, rowIdx);
Wo_est(lin_u) = rvec_Wo;
Wo_est(lin_l) = rvec_Wo;

%result
fprintf('Estimated Wo(inf):\n'); disp(Wo_est);
fprintf('True      Wo(inf):\n'); disp(Wo_true);

rel_err = norm(Wo_est - Wo_true,'fro') / norm(Wo_true,'fro');
fprintf('Relative error: %.4e\n\n', rel_err);

residual = A'*Wo_est + Wo_est*A + CTC;
fprintf('Lyapunov residual ||A^T Wo + Wo A + C^T C||_F = %.4e\n\n', ...
        norm(residual,'fro'));

%heatmap skipped
all_vals   = [Wo_true(:); Wo_est(:)];
clim_range = [min(all_vals), max(all_vals)];

fig = figure('Position',[100 100 1150 420]);

subplot(1,3,1);
imagesc(Wo_est, clim_range);
axis square; colormap(gca,'turbo'); colorbar;
xlabel('$j$','Interpreter','latex','FontSize',12);
ylabel('$i$','Interpreter','latex','FontSize',12);
title('Data-driven $\hat{G}_o(\infty)$','Interpreter','latex','FontSize',12);
xticks(1:n); yticks(1:n);

subplot(1,3,2);
imagesc(Wo_true, clim_range);
axis square; colormap(gca,'turbo'); colorbar;
xlabel('$j$','Interpreter','latex','FontSize',12);
ylabel('$i$','Interpreter','latex','FontSize',12);
title('True $G_o(\infty)$','Interpreter','latex','FontSize',12);
xticks(1:n); yticks(1:n);

subplot(1,3,3);
E_mat = abs(Wo_est - Wo_true);
imagesc(E_mat);
axis square; colormap(gca,'hot'); colorbar;
xlabel('$j$','Interpreter','latex','FontSize',12);
ylabel('$i$','Interpreter','latex','FontSize',12);
title(sprintf('$|\\hat{G}_o - G_{o,{\\rm true}}|$, max=%.2e', ...
      max(E_mat(:))),'Interpreter','latex','FontSize',12);
xticks(1:n); yticks(1:n);

sgtitle(sprintf(['5-state: data-driven vs true observability Gramian' ...
                 '   |   rel. error = %.2e'], rel_err), ...
        'FontSize',13,'FontWeight','normal');

print(fig,'n5_obs_gramian_heatmap','-dpng','-r300');
fprintf('Saved n5_obs_gramian_heatmap.png\n');

fprintf('\nFirst row of D1:\n');
fprintf('%.4f  ', D1(1,:)); fprintf('\n\n');
fprintf('d1 vector (first 5):\n');
fprintf('%.4f  ', d1(1:5)'); fprintf('\n\n');

%lvec function
function L = local_lvec_batch(Z, rowIdx, colIdx, isDiag)
    L            = Z(rowIdx,:) .* Z(colIdx,:);
    L(~isDiag,:) = 2 * L(~isDiag,:);
end