clear; clc;
t_start = tic;
rng(42);

noise_levels = [0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2];
noisy_probes = false;
q_factor     = 3;          % q = q_factor * nv (lower it if memory is tight)

% load system 
load('CDplayer.mat','A','B'); %from directory
A = full(A);  B = full(B);
n  = size(A,1);
nv = n*(n+1)/2;
q  = q_factor * nv;
fprintf('n = %d, nv = %d, q = %d\n', n, nv, q);

% designing experiment
maxRe  = max(abs(real(eig(A))));
maxOsc = max(abs(imag(eig(A))));
h  = 2 / maxRe;
K  = ceil(h / (pi/maxOsc/10));
K  = max(K, 2000);
dt = h / K;
fprintf('h = %.6g, K = %d, dt = %.3e\n\n', h, K, dt);

% experiment data and the probes (generated once)
X1 = randn(n, q);
[Q_orth,~] = qr(randn(n,n));
X1(:,1:n) = Q_orth * diag(1 + 2*rand(n,1));
E0 = X1(:,1:n);

eAh  = expm(A*h);          % simulation of the experiments 
Ed   = expm(A*dt);         % simulation of the experiments 
E_h  = eAh * E0;

G_true = lyap(A, B*B');    % validation only

[rowIdx, colIdx] = find(triu(true(n)));
isDiag = (rowIdx == colIdx);
lin_u  = sub2ind([n n], rowIdx, colIdx);
lin_l  = sub2ind([n n], colIdx, rowIdx);

fprintf('%-12s %-15s\n','noise level','relative error');
fprintf('%-12s %-15s\n','-----------','--------------');
results = zeros(numel(noise_levels),1);

for it = 1:numel(noise_levels)
    nl = noise_levels(it);
    nz = @(X) X + nl * randn(size(X)) .* max(abs(X), 1e-12);

    %noisy measurements of the n experiments 
    E0_n  = nz(E0);
    E_h_n = nz(E_h);
    X1_n  = X1;
    X1_n(:,1:n) = E0_n;
    if noisy_probes
        X1_n(:,n+1:end) = nz(X1(:,n+1:end));
    end

    % data-driven quantities from noisy data 
    M_n = E_h_n / E0_n;
    c_n = E0_n \ B;

    % d2, trapezoid over noisy trajectory samples
    d2acc = zeros(q,1);
    E = E0;                                   % clean state (simulation)
    for k = 0:K
        if k == 0
            Em = E0_n;                        % measured E(0)
        elseif k == K
            Em = E_h_n;                       % measured E(h)
        else
            Em = nz(E);                       % measured E(t_k)
        end
        g = Em * c_n;
        s = X1_n' * g;
        if k==0 || k==K, w = 0.5; else, w = 1; end
        d2acc = d2acc + w * sum(s.^2, 2);
        if k < K
            E = Ed * E;
        end
    end
    d2_n = -dt * d2acc;

    % D2 from noisy M and noisy X1 
    Zh = M_n' * X1_n;
    L0 = local_lvec_batch(X1_n, rowIdx, colIdx, isDiag);
    Lh = local_lvec_batch(Zh,   rowIdx, colIdx, isDiag);
    D2_n = (Lh - L0)';
    clear L0 Lh Zh

    % solving
    rvec_X = D2_n \ d2_n;
    X_est_n = zeros(n,n);
    X_est_n(lin_u) = rvec_X;
    X_est_n(lin_l) = rvec_X;
    clear D2_n

    results(it) = norm(X_est_n - G_true,'fro') / norm(G_true,'fro');
    fprintf('%-12.2e %-15.6e\n', nl, results(it));
end

fprintf('\nError should grow roughly with the noise level (and not stay at\n');
fprintf('~1e-15, which would only reflect noise-free exact data).\n');

% plot
nzmask = noise_levels > 0;
figure;
loglog(noise_levels(nzmask), results(nzmask), '-o', 'LineWidth', 1.5); hold on;
loglog(noise_levels(nzmask), noise_levels(nzmask), '--k');
grid on;
xlabel('noise level'); ylabel('relative error');
legend('estimated Gramian', 'error = noise level', 'Location','northwest');
title('Controllability Gramian: error vs measurement noise');

save('controllability_noise_results.mat','noise_levels','results');
fprintf('\nTotal time: %.2f s (%.2f min)\n', toc(t_start), toc(t_start)/60);


function L = local_lvec_batch(Z, rowIdx, colIdx, isDiag)
    L = Z(rowIdx,:) .* Z(colIdx,:);
    L(~isDiag,:) = 2*L(~isDiag,:);
end