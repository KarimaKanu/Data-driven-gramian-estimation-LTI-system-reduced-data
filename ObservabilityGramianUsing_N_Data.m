clear; clc;
t_start = tic;
rng(42);   %random seed
% q = q_factor * nv 
q_factor      = 3;       %for 3 times the require equations
do_validation = true;    % uses A (lyap), after the estimates are done
do_rank       = false;   % rank(D1) check is slow at n = 120

% load system 
S = load('CDplayer.mat','A','B','C'); %use the appropriate directory
A = full(S.A);  B = full(S.B);  C = full(S.C);
n  = size(A,1);
nv = n*(n+1)/2;  % number of unknowns
q  = q_factor * nv;  % number equation we take for dull column rank of D_1
fprintf('n = %d, nv = %d, q = %d, p = %d outputs, m = %d inputs\n\n', ...
        n, nv, q, size(C,1), size(B,2));

% time horizon and sampling integral part 
maxRe  = max(abs(real(eig(A))));
maxOsc = max(abs(imag(eig(A))));
h  = 2 / maxRe;
K  = max(ceil(h / (pi/maxOsc/10)), 2000);
dt = h / K;
fprintf('h = %.6g, K = %d samples, dt = %.3e\n\n', h, K, dt);

% probe vectors and initial states
% first n measured experiments (E0), rest = probes
X1 = randn(n, q);
[Q_orth,~] = qr(randn(n,n));
X1(:,1:n) = Q_orth * diag(1 + 2*rand(n,1));
E0 = X1(:,1:n);
fprintf('cond(E0) = %.4e, rank(E0) = %d\n\n', cond(E0), rank(E0));


% Experiment: only block that uses A/ Mimics taking data from the
% trajectories
% Streams the n experiments and accumulates the time integrals
%   PC = int E(t)' C'C E(t) dt     (from measured outputs C*E(t))
%   PI = int E(t)' E(t)    dt      (from measured states E(t))
eAh = expm(A*h);                % simulation 
Ed  = expm(A*dt);               % simulation 
E_h = eAh * E0;                 % endpoints of the n experiments

PC = zeros(n);  PI = zeros(n);
E  = E0;
fprintf('Streaming %d samples of the n experiments...\n', K+1);
for k = 0:K
    CE = C * E;                          % measured outputs of the n experiments
    if k==0 || k==K, w = 0.5; else, w = 1; end
    PC = PC + w * (CE' * CE);
    PI = PI + w * (E'  * E);
    if k < K
        E = Ed * E;                      % next sample (simulated)
    end
end
PC = dt * PC;   PI = dt * PI;


% Core data-driven part no usage of the system matrix form here on
M     = E_h / E0;               % = e^{Ah}
Acoef = E0 \ X1;                % x_i1 = E0 * a_i  ->  e^{At} x_i1 = E(t) a_i

X2 = M * X1;                    % x_i(h) for every column, via M

% right-hand sides: d1(i) = -int ||.||^2 along the trajectory of x_i1
d1_obs = -sum(Acoef .* (PC * Acoef), 1)';   % Q = C'C
d1_I   = -sum(Acoef .* (PI * Acoef), 1)';   % Q = I
fprintf('||d1_obs|| = %.4e, ||d1_I|| = %.4e\n\n', norm(d1_obs), norm(d1_I));


% D1, row i = lvec(x_i(h)) - lvec(x_i(0))
% built directly as q x nv

[rowIdx, colIdx] = find(triu(true(n)));
sc = 1 + double(rowIdx ~= colIdx)';          % 1 x nv, factor 2 off-diagonal

X1t = X1';  X2t = X2';
D1  = X2t(:,rowIdx) .* X2t(:,colIdx);
D1  = D1 - X1t(:,rowIdx) .* X1t(:,colIdx);
D1  = D1 .* sc;
clear X1t X2t

if do_rank
    fprintf('rank(D1) = %d (need %d)\n\n', rank(D1), nv);
end


% One solve, two right-hand sides, for I and C'C

fprintf('Solving D1 * [rvec(Wo), rvec(Y)] = [d1_obs, d1_I] ...\n');
R = D1 \ [d1_obs, d1_I];

lin_u = sub2ind([n n], rowIdx, colIdx);
lin_l = sub2ind([n n], colIdx, rowIdx);
Wo_est = zeros(n);  Wo_est(lin_u) = R(:,1);  Wo_est(lin_l) = R(:,1);
Y_est  = zeros(n);  Y_est(lin_u)  = R(:,2);  Y_est(lin_l)  = R(:,2);

fprintf('Residual (obs): %.3e   Residual (Y): %.3e\n\n', ...
    norm(D1*R(:,1)-d1_obs)/norm(d1_obs), norm(D1*R(:,2)-d1_I)/norm(d1_I));
clear D1


% STAGE 1 RESULT: observability Gramian

fprintf('===== STAGE 1: observability Gramian =====\n');
ev = eig((Wo_est+Wo_est')/2);
fprintf('min eig(Wo_est) = %.4e (should be >= 0)\n', min(ev));
if do_validation
    Wo_true = lyap(A', C'*C);                         % validation only
    rel_err_Wo = norm(Wo_est - Wo_true,'fro')/norm(Wo_true,'fro');
    fprintf('Relative error of Wo_est vs true: %.6e\n\n', rel_err_Wo);
end


% STAGE 2: input that maximizes tr(G(inf)), ||B||_F <= 1
% tr(G(inf)) = tr(B' Y B), Y = int e^{A't} e^{At} dt

fprintf('===== STAGE 2: maximizing input =====\n');
Y_sym = (Y_est + Y_est')/2;

% (i) unconstrained: unit eigenvector of the largest eigenvalue of Y
[V, Dv] = eig(Y_sym, 'vector');
[lam_max, imax] = max(real(Dv));
B1 = real(V(:,imax));  B1 = B1/norm(B1);
fprintf('(i)  predicted max tr(G) = lambda_max(Y_est) = %.4f\n', lam_max);

% (ii) diagonal / single node: best node = argmax diag(Y)
[val_node, k_node] = max(diag(Y_sym));
B2 = zeros(n,1);  B2(k_node) = 1;
fprintf('(ii) best node = %d, predicted tr(G) = %.4f\n\n', k_node, val_node);

% data-driven prediction for the original B (same ||B||_F <= 1 budget)
Bn = B / norm(B,'fro');
tr_orig_pred = trace(Bn' * Y_sym * Bn);

fprintf('%-34s %12s\n', 'Configuration', 'tr(G) (data-driven)');
fprintf('%-34s %12.4f\n', 'Original B (normalized)', tr_orig_pred);
fprintf('%-34s %12.4f\n', 'Optimal single node  B2', trace(B2'*Y_sym*B2));
fprintf('%-34s %12.4f\n', 'Optimal direction    B1', trace(B1'*Y_sym*B1));

if do_validation
    Y_true = lyap(A', eye(n));                        % validation only
    rel_err_Y = norm(Y_est - Y_true,'fro')/norm(Y_true,'fro');
    fprintf('\nRelative error of Y_est vs true: %.6e\n', rel_err_Y);

    [Vt, Dt] = eig((Y_true+Y_true')/2, 'vector');
    [lam_true, it] = max(real(Dt));
    B1_true = real(Vt(:,it));  B1_true = B1_true/norm(B1_true);
    [~, k_true] = max(diag(Y_true));

    fprintf('True best node = %d (estimated: %d)\n', k_true, k_node);
    fprintf('\nACTUAL tr(G) with lyap(A, B*B'') -- validation only:\n');
    fprintf('%-34s %12.4f\n', 'Original B (normalized)', trace(lyap(A, Bn*Bn')));
    fprintf('%-34s %12.4f\n', 'Estimated optimal node  B2', trace(lyap(A, B2*B2')));
    fprintf('%-34s %12.4f\n', 'Estimated optimal dir   B1', trace(lyap(A, B1*B1')));
    fprintf('%-34s %12.4f\n', 'True optimal dir (lambda_max Y*)', lam_true);
    fprintf('Alignment |B1_est''*B1_true| = %.6f\n', abs(B1'*B1_true));
end

save('observability_and_max_result.mat', 'Wo_est','Y_est','B1','B2', ...
     'k_node','lam_max','tr_orig_pred','-v7.3');
fprintf('\nTotal time: %.2f s (%.2f min)\n', toc(t_start), toc(t_start)/60);