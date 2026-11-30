clear; clc;
t_start = tic;
rng(42);

do_validation  = true;    % uses A (lyap) AFTER solving, for error only
do_diagnostics = true;    % rank(D2), cond(D2): slow for n = 120

% load system 
load('CDplayer.mat','A','B'); %% Load from the appropriate directory
A = full(A);  B = full(B);

n  = size(A,1);
nv = n*(n+1)/2;
q  = 3*nv;
fprintf('n = %d, nv = %d, q = %d\n\n', n, nv, q);

% time horizon + sampling integral part 
maxRe = max(abs(real(eig(A))));
h     = 2 / maxRe;
maxOsc = max(abs(imag(eig(A))));
if maxOsc > 0
    K = ceil(h / (pi/maxOsc/10));    % 10x oversampling of fastest oscillation
else
    K = 2000;
end
K  = max(K, 2000);
dt = h / K;
fprintf('h = %.6g, K = %d samples, dt = %.3e\n\n', h, K, dt);


% probe vectors and initial states
% first n columns = E0 (the only ones we need experiments)
% remaining q-n columns = random probe vectors generated

X1 = randn(n, q);    %randomly takes initial states
[Q_orth,~] = qr(randn(n,n));  %Conditioning
X1(:,1:n) = Q_orth * diag(1 + 2*rand(n,1));
E0 = X1(:,1:n);
fprintf('cond(E0) = %.4e, rank(E0) = %d\n', cond(E0), rank(E0));


% Experiment: only block that uses A/ Mimics taking data from the
% trajectories
% Produces E_h = E(h) and streams the samples E(t_k)
eAh = expm(A*h);
E_h = eAh * E0;                 % endpoints of the n experiments
Ed  = expm(A*dt);               % one-sample propagator (simulation only)


% Core data-driven part no usage of the system matrix form here on
M = E_h / E0;                   % = e^{Ah}, from data
c = E0 \ B;                     % n x m: B = E0*c, so e^{At}B = E(t)*c (m = #inputs)

% right hand integration
% d2(i) = -int_0^h (x_i1' g(t))^2 dt, g(t_k) = E(t_k) c
% trapezoid rule, streamed over t_k (nothing of size n x n x K stored)
fprintf('Integrating d2 over %d samples...\n', K+1);
d2acc = zeros(q,1);
E = E0;
for k = 0:K
    g = E * c;                  % sample of e^{At_k} B from the experiments
    s = X1' * g;                % q x 1
    if k==0 || k==K, w = 0.5; else, w = 1; end
    d2acc = d2acc + w * sum(s.^2, 2);   % sum over the m input columns of B
    if k < K
        E = Ed * E;             % next measured sample E(t_{k+1}) (simulated)
    end
end
d2 = -dt * d2acc;
fprintf('||d2|| = %.4e\n\n', norm(d2));

% BUILD D2: row i = lvec(M' x_i1) - lvec(x_i1)
[rowIdx, colIdx] = find(triu(true(n)));
isDiag = (rowIdx == colIdx);

Zh = M' * X1;
L0 = local_lvec_batch(X1, rowIdx, colIdx, isDiag);
Lh = local_lvec_batch(Zh, rowIdx, colIdx, isDiag);
D2 = (Lh - L0)';                % q x nv
clear L0 Lh Zh

if do_diagnostics
    fprintf('rank(D2) = %d (need %d)\n', rank(D2), nv);
end


% SOLVE D2 * rvec(G) = d2
fprintf('Solving...\n');
rvec_X = D2 \ d2;

X_est = zeros(n,n);
X_est(sub2ind([n n], rowIdx, colIdx)) = rvec_X;
X_est(sub2ind([n n], colIdx, rowIdx)) = rvec_X; %converting rvecX to X
resid = norm(D2*rvec_X - d2)/norm(d2);
fprintf('Relative residual ||D2 x - d2||/||d2|| = %.3e\n', resid);


% Getting the gramian using traditional method (uses A)
if do_validation
    G_true  = lyap(A, B*B');
    rel_err = norm(X_est - G_true,'fro') / norm(G_true,'fro');
    fprintf('Relative error vs true Gramian: %.6e\n', rel_err);
    fprintf('||M - expm(A*h)||/||expm(A*h)|| = %.3e\n', ...
            norm(M - eAh,'fro')/norm(eAh,'fro'));
    if do_diagnostics
        kappa = cond(D2);
        fprintf('cond(D2) = %.4e, predicted floor ~ cond^2*eps = %.4e\n', ...
                kappa, kappa^2*eps);
    end
    save('controllability_result.mat','X_est','G_true','rel_err','-v7.3');
else
    save('controllability_result.mat','X_est','-v7.3');
end

fprintf('\nTotal time: %.2f s (%.2f min)\n', toc(t_start), toc(t_start)/60);


% Lvec function
function L = local_lvec_batch(Z, rowIdx, colIdx, isDiag)
    L = Z(rowIdx,:) .* Z(colIdx,:);
    L(~isDiag,:) = 2*L(~isDiag,:);
end