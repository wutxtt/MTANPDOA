function PlotSimilarityTrend(dataNames, numRuns, maxIt)
% PlotSimilarityTrend - 聚合并绘制任务相似度演化趋势
% 对 SimilarityTrend/ 目录下已由 NPDOA_FeatureSelection_Trend 生成的数据
% （[dataName]_simHistory_run[1..numRuns].mat）进行多运行聚合（均值±std），
% 绘制三个任务对相似度 S(1,2), S(1,3), S(2,3) 随迭代的演化曲线，
% 并叠加自适应阈值 tau(gen)=0.4+0.2*(gen/maxIt)，用于审稿意见1(趋势稳健性)分析。
%
% 输入：
%   dataNames : cell，如 {'Sonar','ORL','GLI_85'}
%   numRuns   : 每个数据集的独立运行次数（聚合统计用）
%   maxIt     : 迭代次数，与算法中一致（默认 50）

if nargin < 3 || isempty(maxIt), maxIt = 50; end

inDir = fullfile(fileparts(mfilename('fullpath')), 'SimilarityTrend');
figDir = fullfile(inDir, 'figs');
if ~exist(figDir, 'dir'), mkdir(figDir); end

g = (1:maxIt)';                       % 代数轴
tau = 0.4 + 0.2 * (g / maxIt);        % 自适应阈值，与 taskSimilarityBasedTransfer 一致
pairNames = {'S(1,2)', 'S(1,3)', 'S(2,3)'};

% 保存跨数据集的统计表
reportRows = {};

% 组合图（每数据集一个子图）
ff = figure('Name', 'Similarity Evolution across Datasets', 'Color', 'w');
nD = length(dataNames);
cols = [0.85 0.33 0.10; 0.08 0.55 0.42; 0.20 0.35 0.68];   % 三对相似度颜色

for ds = 1:nD
    dName = dataNames{ds};
    % ---- 聚合多运行 ----
    simStack = []; ir = NaN; dim = NaN;
    for r = 1:numRuns
        f = fullfile(inDir, sprintf('%s_simHistory_run%d.mat', dName, r));
        if exist(f, 'file') == 0
            warning('缺少文件: %s （请先运行 NPDOA_FeatureSelection_Trend）', f);
            continue;
        end
        S = load(f, 'simHistory', 'imbal', 'featNum');
        simStack = cat(3, simStack, S.simHistory);   % maxIt x 3 x runs
        ir  = S.imbal; dim = S.featNum;
    end
    if isempty(simStack)
        warning('数据集 %s 无任何运行结果，跳过。', dName);
        continue;
    end

    meanSim = mean(simStack, 3, 'omitnan');     % maxIt x 3
    stdSim  = std(simStack, 0, 3, 'omitnan');

    % ---- 稳健性统计 ----
    actRate = zeros(1,3); lateCV = zeros(1,3);
    for p = 1:3
        sim = meanSim(:, p);
        actRate(p) = mean(sim(g>1) > tau(g>1));                      % 迁移激活率(生效代数占比)
        lateIdx = find(g > 0.6*maxIt);                              % 后期60%~100%
        lateCV(p) = std(sim(lateIdx)) / max(mean(sim(lateIdx)), eps);% 后期波动(变异系数)
    end
    reportRows{end+1} = {dName, sprintf('IR=%.1f', ir), sprintf('D=%d', dim), ...
        sprintf('%.2f', actRate(1)), sprintf('%.2f', lateCV(1)), ...
        sprintf('%.2f', actRate(3)), sprintf('%.2f', lateCV(3))};
    fprintf('\n[%s] IR=%.1f, D=%d\n', dName, ir, dim);
    fprintf('  激活率 S12/S13/S23: %.2f / %.2f / %.2f\n', actRate);
    fprintf('  后期CV  S12/S13/S23: %.2f / %.2f / %.2f\n', lateCV);

    % ---- 每数据集单独图 ----
    f1 = figure('Name', dName, 'Color', 'w', 'Position', [80 80 760 520]);
    hold on; grid on;
    for p = 1:3
        xc = meanSim(:,p); sc = stdSim(:,p);
        valid = ~isnan(xc);
        patch([g(valid); flipud(g(valid))], ...
              [xc(valid)+sc(valid); flipud(xc(valid)-sc(valid))], ...
              cols(p,:), 'FaceAlpha', 0.15, 'EdgeColor', 'none');
        plot(g(valid), xc(valid), 'Color', cols(p,:), 'LineWidth', 2);
    end
    plot(g, tau, '--k', 'LineWidth', 1.5);
    xlabel('Generation'); ylabel('Task Similarity');
    legend([pairNames, {'Threshold \tau(gen)'}], 'Location', 'best');
    title(sprintf('%s  (IR=%.1f, D=%d)', dName, ir, dim));
    xlim([1 maxIt]); ylim([0 1]);
    saveas(f1, fullfile(figDir, sprintf('%s_SimilarityTrend.png', dName)));

    % ---- 组合图子图 ----
    figure(ff); subplot(ceil(nD/2), 2, ds); hold on; grid on;
    for p = 1:3
        valid = ~isnan(meanSim(:,p));
        plot(g(valid), meanSim(valid,p), 'Color', cols(p,:), 'LineWidth', 2);
    end
    plot(g, tau, '--k', 'LineWidth', 1.5);
    xlim([1 maxIt]); ylim([0 1]); xlabel('Generation'); ylabel('Similarity');
    title(sprintf('%s (IR=%.1f, D=%d)', dName, ir, dim));
    if ds == 1
        legend([pairNames, {'\tau(gen)'}], 'Location', 'best');
    end
end
saveas(ff, fullfile(figDir, 'SimilarityTrend_AllDatasets.png'));

% ---- 汇总表输出 ----
fprintf('\n===== 稳健性汇总表 =====\n');
fprintf('Dataset      IR     D       ActRate(S12)  LateCV(S12)  ActRate(S23)  LateCV(S23)\n');
for i = 1:numel(reportRows)
    fprintf('%-12s %-6s %-8s   %-6s   %-8s   %-6s   %-8s\n', reportRows{i}{:});
end
fprintf('\n图片已保存至: %s\n', figDir);
end