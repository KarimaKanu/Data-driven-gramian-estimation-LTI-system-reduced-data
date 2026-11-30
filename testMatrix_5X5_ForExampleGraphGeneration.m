% n5_all_segments_color_3fig_bold.m
% Same as n5_all_segments_color_3fig.m, with all labels bold:
%   - tick labels:   set(ax,'FontWeight','bold')
%   - LaTeX text (axis labels, titles, legend): FontWeight is ignored by
%     the LaTeX interpreter, so bold is written into the strings with
%     \mathbf{...} (math) and \textbf{...} (text).
% ============================================
clear; clc;

A = [-6,  1, -2,  1,  0;
      1, -5,  1, -1,  1;
     -1,  2, -7,  0,  1;
      2, -1,  1, -6, -1;
      0,  1, -2,  1, -5];

B   = [1; -1; 2; 0; 1];
n   = size(A,1);
h   = 2 / max(abs(real(eig(A))));
q   = 5;

fprintf('n=%d  h=%.6f\n\n', n, h);

X1 = [
    1.7495, -0.2861, -0.4846, -2.6533, -0.0083, -0.3196, -0.5366,  0.3154,  0.4211, -1.0656, -0.8862, -0.4757,  0.6897,  0.5612, -1.3055;
    -1.1195,  0.7368,  1.5746, -0.0311, -0.6834,  1.0956, -0.3096,  0.7258,  1.5491,  0.6301,  0.0735,  0.7323, -0.6426, -0.1781, -0.5740;
    -0.2044, -0.4865, -0.1858, -0.3805,  0.0890,  0.0637,  0.2963,  1.4028, -1.5469,  1.2956, -0.2373, -1.2323, -0.1724,  0.0918,  1.0676;
    -1.0616,  0.2173,  0.1178, -1.6841, -1.1858,  0.6001,  0.6956,  1.0877,  0.5338,  0.3952,  0.1229,  1.2091, -0.8431, -0.1419,  0.3854;
    -1.5775,  1.3109, -0.7929, -0.0717,  2.1567, -0.8294, -0.5294,  1.5617, -1.0802, -0.4321,  0.5161,  0.4554,  0.5937,  0.3705,  1.3454
    ];
eAh = expm(A*h);
X2  = eAh * X1;

% ============================================
% Style definitions
% ============================================
colors = [
    0.00, 0.45, 0.70;   % x1: blue
    0.85, 0.33, 0.10;   % x2: orange-red
    0.47, 0.67, 0.19;   % x3: green
    0.49, 0.18, 0.56;   % x4: purple
    0.93, 0.69, 0.13;   % x5: amber
];
linestyles    = {'-', '--', '-.', ':', '-'};
linewidths    = [2.0, 1.8, 1.8, 2.0, 1.4];
markers       = {'',  '',  '',  '',  'o'};
markerspacing = 25;
state_names   = {'$\mathbf{x_1(t)}$','$\mathbf{x_2(t)}$','$\mathbf{x_3(t)}$', ...
                 '$\mathbf{x_4(t)}$','$\mathbf{x_5(t)}$'};

t_plot = linspace(0, h, 500);

% ============================================
% FIGURES
% ============================================
segs_per_fig  = 3;
aspect_ratio  = 1.3;   % subplot width:height ratio (>1 = wider than tall)
n_figs       = ceil(q / segs_per_fig);

for fig_idx = 1:n_figs

    seg_start = (fig_idx-1)*segs_per_fig + 1;
    seg_end   = min(fig_idx*segs_per_fig, q);
    seg_list  = seg_start:seg_end;

    fig = figure('Position',[50 50 400*segs_per_fig 480]);
    axes_list = gobjects(length(seg_list), 1);

    for jj = 1:length(seg_list)
        seg = seg_list(jj);

        % Simulate
        x_traj = zeros(n, length(t_plot));
        for k = 1:length(t_plot)
            x_traj(:,k) = expm(A*t_plot(k)) * X1(:,seg);
        end

        ax = subplot(1, segs_per_fig, jj);
        hold(ax, 'on');

        line_handles = gobjects(n, 1);

        for s = 1:n
            col = colors(s,:);
            ls  = linestyles{s};
            lw  = linewidths(s);
            mk  = markers{s};

            if isempty(mk)
                line_handles(s) = plot(ax, t_plot, x_traj(s,:), ...
                    'LineStyle', ls, ...
                    'Color',     col, ...
                    'LineWidth', lw);
            else
                idx = 1:markerspacing:length(t_plot);
                line_handles(s) = plot(ax, t_plot, x_traj(s,:), ...
                    'LineStyle',      ls, ...
                    'Color',          col, ...
                    'LineWidth',      lw, ...
                    'Marker',         mk, ...
                    'MarkerIndices',  idx, ...
                    'MarkerSize',     4, ...
                    'MarkerFaceColor',col);
            end

            % X1 dot at t=0 (excluded from legend)
            plot(ax, 0, X1(s,seg), '.', ...
                 'Color',      col, ...
                 'MarkerSize', 12, ...
                 'HandleVisibility','off');

            % X2 square at t=h (excluded from legend)
            plot(ax, h, X2(s,seg), 's', ...
                 'Color',           col, ...
                 'MarkerSize',      6, ...
                 'MarkerFaceColor', col, ...
                 'HandleVisibility','off');
        end

        % Vertical line at t=h (excluded from legend)
        y_lo = min(x_traj(:));
        y_hi = max(x_traj(:));
        pad  = 0.10 * max(abs(y_hi - y_lo), 0.1);
        plot(ax, [h h], [y_lo-pad, y_hi+pad], ...
             '--', 'Color', [0.35 0.35 0.35], 'LineWidth', 1.3, ...
             'HandleVisibility','off');

        hold(ax, 'off');

        xlim(ax, [0 h]);
        ylim(ax, [y_lo-pad, y_hi+pad]);

        % ---- bold labels ----
        xlabel(ax, '$\mathbf{t}$',    'Interpreter','latex','FontSize', 12, 'FontWeight','bold');
        ylabel(ax, '$\mathbf{x(t)}$', 'Interpreter','latex','FontSize', 12, 'FontWeight','bold');
        title(ax, sprintf('\\textbf{Seg.\\ %d:} $\\mathbf{x([t_{%d1},t_{%d2}],x_{%d1})}$', ...
                          seg,seg,seg,seg), ...
              'Interpreter','latex','FontSize',12);
        grid(ax,'on'); box(ax,'on');
        set(ax, 'FontWeight','bold');            % tick labels

        % Legend only on the first subplot of each figure
        if jj == 1
            lg = legend(ax, line_handles, state_names, ...
                        'Interpreter','latex', ...
                        'Location',   'best', ...
                        'FontSize',   10, ...
                        'FontWeight', 'bold', ...
                        'Box',        'on');
        end

        axes_list(jj) = ax; %#ok<AGROW>
    end

    % --- Force every subplot into a box with a fixed width:height ratio ---
    drawnow;
    for jj = 1:length(seg_list)
        ax = axes_list(jj);
        set(ax, 'Units', 'pixels');
        pos = get(ax, 'Position');

        if pos(3) / pos(4) > aspect_ratio
            new_h = pos(4);
            new_w = new_h * aspect_ratio;
        else
            new_w = pos(3);
            new_h = new_w / aspect_ratio;
        end

        newpos = [pos(1) + (pos(3)-new_w)/2, ...
                  pos(2) + (pos(4)-new_h)/2, ...
                  new_w, new_h];
        set(ax, 'Position', newpos);

        try
            set(ax, 'PositionConstraint', 'innerposition');
        catch
            set(ax, 'ActivePositionProperty', 'position');  % older MATLAB
        end

        set(ax, 'Units', 'normalized');
    end

    fname = sprintf('n5_segments_fig%d', fig_idx);
    exportgraphics(fig, [fname '.png'], 'Resolution', 300);
    exportgraphics(fig, [fname '.pdf'], 'ContentType', 'vector');
    fprintf('Saved %s.png and .pdf (segments %d-%d)\n', fname, seg_start, seg_end);
end

% ============================================
% Print X2 for paper
% ============================================
fprintf('\nX2 = expm(A*h) * X1:\n\n');
for r = 1:n
    fprintf('  '); fprintf('%8.4f  ', X2(r,:)); fprintf('\n');
end

fprintf('\nX2 in LaTeX pmatrix format:\n');
fprintf('X_2 = \\begin{pmatrix}\n');
for r = 1:n
    for c = 1:q
        if c < q; fprintf('%.4f & ', X2(r,c));
        else;      fprintf('%.4f',   X2(r,c));
        end
    end
    if r < n; fprintf(' \\\\\n'); else; fprintf('\n'); end
end
fprintf('\\end{pmatrix}\n');