clear; clc;
t_start = tic;
rng(42);

noise_levels = [0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2];
noisy_probes = false;
q_factor     = 3;

% load system 
S = load('CDplayer.mat','A','B','C'); %directory
A = full(S.A);  C = full(S.C);
n  = size(A,1);
nv = n*(n+1)/2;
q  = q_factor * nv;
fprintf('n = %d, nv = %d, q = %d\n', n, nv, q);

% experiment design 
maxRe  = max(abs(real(eig(A))));
maxOsc = max(abs(imag(eig(A))));
h  = 2 / maxRe;
K  = max(ceil(h / (pi/maxOsc/10)), 2000);
dt = h / K;
fprintf('h = %.6g, K = %d, dt = %.3e\n\n', h, K, dt);

% experiment data and probes (generated once)
X1 = randn(n, q);
[Q_orth,~] = qr(randn(n,n));
X1(:,1:n) = Q_orth * diag(1 + 2*rand(n,1));
E0  = X1(:,1:n);

eAh = expm(A*h);                 % simulation only
Ed  = expm(A*dt);                % simulation only
E_h = eAh * E0;

% ground truth 
Wo_true = lyap(A', C'*C);
Y_true  = lyap(A', eye(n));

[rowIdx, colIdx] = find(triu(true(n)));
sc    = 1 + double(rowIdx ~= colIdx)';
lin_u = sub2ind([n n], rowIdx, colIdx);
lin_l = sub2ind([n n], colIdx, rowIdx);

fprintf('%-12s %-18s %-18s\n','noise level','rel. err Wo (obs)','rel. err Y (Q=I)');
fprintf('%-12s %-18s %-18s\n','-----------','-----------------','----------------');
err_Wo = zeros(numel(noise_levels),1);
err_Y  = zeros(numel(noise_levels),1);

for it = 1:numel(noise_levels)
    nl = noise_levels(it);
    nz = @(X) X + nl * randn(size(X)) .* max(abs(X), 1e-12);

    % noisy measurements of the n experiments 
    E0_n  = nz(E0);
    E_h_n = nz(E_h);
    X1_n  = X1;
    X1_n(:,1:n) = E0_n;
    if noisy_probes
        X1_n(:,n+1:end) = nz(X1(:,n+1:end));
    end

    %  data-driven quantities from noisy data 
    M_n     = E_h_n / E0_n;
    Acoef_n = E0_n \ X1_n;
    X2_n    = M_n * X1_n;

    % time integrals from noisy state samples
    PC = zeros(n);  PI = zeros(n);
    E  = E0;                                  % clean state (simulation)
    for k = 0:K
        if k == 0
            Em = E0_n;
        elseif k == K
            Em = E_h_n;
        else
            Em = nz(E);                       % measured E(t_k)
        end
        CE = C * Em;                          % outputs from the measured states
        if k==0 || k==K, w = 0.5; else, w = 1; end
        PC = PC + w * (CE' * CE);
        PI = PI + w * (Em' * Em);
        if k < K
            E = Ed * E;
        end
    end
    PC = dt * PC;  PI = dt * PI;

    d1_obs = -sum(Acoef_n .* (PC * Acoef_n), 1)';
    d1_I   = -sum(Acoef_n .* (PI * Acoef_n), 1)';

    % D1 from noisy M and noisy X1 (built q x nv)
    X1t = X1_n';  X2t = X2_n';
    D1  = X2t(:,rowIdx) .* X2t(:,colIdx);
    D1  = D1 - X1t(:,rowIdx) .* X1t(:,colIdx);
    D1  = D1 .* sc;
    clear X1t X2t

    % one solve, two right-hand sides 
    R = D1 \ [d1_obs, d1_I];
    clear D1

    Wo_n = zeros(n);  Wo_n(lin_u) = R(:,1);  Wo_n(lin_l) = R(:,1);
    Y_n  = zeros(n);  Y_n(lin_u)  = R(:,2);  Y_n(lin_l)  = R(:,2);

    err_Wo(it) = norm(Wo_n - Wo_true,'fro') / norm(Wo_true,'fro');
    err_Y(it)  = norm(Y_n  - Y_true ,'fro') / norm(Y_true ,'fro');
    fprintf('%-12.2e %-18.6e %-18.6e\n', nl, err_Wo(it), err_Y(it));
end

fprintf('\nError should grow roughly with the noise level (not stay at\n');
fprintf('~1e-15, which only reflects noise-free exact data).\n');

% plotting
nzm = noise_levels > 0;
figure;
loglog(noise_levels(nzm), err_Wo(nzm), '-o', 'LineWidth', 1.5); hold on;
loglog(noise_levels(nzm), err_Y(nzm),  '-s', 'LineWidth', 1.5);
loglog(noise_levels(nzm), noise_levels(nzm), '--k');
grid on;
xlabel('noise level'); ylabel('relative error');
legend('Observability Gramian W_o', 'Y (Q = I)', 'error = noise level', ...
       'Location','northwest');
title('Data-driven Gramians: error vs measurement noise');

save('observability_noise_results.mat','noise_levels','err_Wo','err_Y');
fprintf('\nTotal time: %.2f s (%.2f min)\n', toc(t_start), toc(t_start)/60);