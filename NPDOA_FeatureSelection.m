function [pfs, errTr, selFeatNum, solutions, history] = NPDOA_FeatureSelection(data, label, dataName, fold, FEmax)
%% 面向不平衡数据的多模态多目标特征选择：多任务辅助神经群动力学优化算法
% 输入：data-特征矩阵, label-标签, dataName-数据集名称, fold-交叉验证折数
% 输出：pfs-帕累托特征子集, errTr-训练误差, selFeatNum-选择特征数, solutions-解集

%% 参数初始化
if nargin < 5
    FEmax = 10000;
end
label = label(:);
indices = crossvalind('Kfold', size(data,1), fold);
popNum_main = 100; % 主任务种群规模
popNum_aux = 50;   % 辅助任务种群规模（主任务的一半）

% maxIt = 33; % 66 40 33
% popNum_main = 100; % 主任务种群规模
% popNum_aux = 100;   % 辅助任务种群规模（主任务的一半）25 75 100

% archiveNum = popNum_main;
N = [popNum_main, popNum_aux, popNum_aux];
assert(isscalar(FEmax) && isfinite(FEmax) && FEmax > sum(N) && FEmax==floor(FEmax));

% 多任务参数
numTasks = 3; % 主任务 + 2个辅助任务
taskPopulations = cell(1, numTasks);
taskObjs = cell(1, numTasks);
raw = cell(1,numTasks);
taskArchives = cell(1, numTasks);
taskArchiveObjs = cell(1, numTasks);

% % 存储平衡数据用于任务2
% balancedData = [];
% balancedLabel = [];

%% 特征MIC预计算
fprintf('预计算特征重要性...\n');
rankMIC = GetMIC(data, label);
rankMIC = rankMIC.^2;
if sum(rankMIC) == 0
    rankMIC(:) = 1;
end
rankMIC = rankMIC ./ sum(rankMIC);
% micMatrix = max(rankMIC, rankMIC') ./ max(rankMIC);
% micMatrix = micMatrix ./ max(micMatrix(:));

%% 多任务种群初始化
fprintf('初始化多任务种群...\n');
for t = 1:numTasks
    switch t
        case 1 % 主任务：多目标特征选择
            [taskPopulations{t}, ~] = popInitial(rankMIC, popNum_main);
            [taskObjs{t},raw{t}] = CalcObjs(data,label,taskPopulations{t},indices,1);
            
        case 2 % 辅助任务1：平衡化分类
%             生成平衡数据并初始化种群
            [taskPopulations{t}, balancedData, balancedLabel, balancedRankMIC] = ...
                initializeBalancedTask(rankMIC,popNum_aux,data,label,indices);
            [taskObjs{t},raw{t}] = CalcObjs(data,label,taskPopulations{t},indices,2,balancedData,balancedLabel);


        case 3 % 辅助任务2：多样性任务
            [taskPopulations{t}, ~] = initializeDiversityTask(rankMIC, popNum_aux);
            [taskObjs{t},raw{t}] = CalcObjs(data,label,taskPopulations{t},indices,3);
    end
    
    taskArchives{t} = [];
    taskArchiveObjs{t} = [];
    fprintf('任务 %d 初始化完成: 种群大小 %d\n', t, size(taskPopulations{t}, 1));
end

%% 神经群动力学优化主循环
fprintf('开始多任务优化: %s\n',dataName);
FE = sum(N);
gen = 0;
history.indices = indices;
history.nTrain = arrayfun(@(f) nnz(indices~=f),1:fold);
history.nBalanced = cellfun(@numel,balancedLabel)';
history.FE = FE;
history.FEmax = FEmax;
history.offspring = zeros(0,3);
history.migrants = zeros(0,1);
while FE < FEmax
    gen = gen + 1;
    p = FE/FEmax;
    % 尾轮不足一整代时，按种群大小分配，剩余名额给小数部分最大的任务
    q = N;
    if FEmax-FE < sum(N)
        exact = (FEmax-FE)*N/sum(N);
        q = floor(exact);
        [~,ord] = sort(exact-q,'descend');
        extra = ord(1:FEmax-FE-sum(q));
        q(extra) = q(extra) + 1;
     end
    
    % 步骤1：各任务独立神经群动力学优化（使用任务特定的算子）
    for t = 1:numTasks
        if q(t) == 0
            continue;
        end
        switch t
            case 1
                child = mainTaskNPDOA(taskPopulations{t},taskObjs{t},p,rankMIC);
            case 2
                child = balancedTaskNPDOA(taskPopulations{t},taskObjs{t},p,balancedRankMIC);
            case 3
                child = diversityTaskNPDOA(taskPopulations{t},taskObjs{t},p);
        end
        rows = 1:N(t);
        if q(t) < N(t)
            rows = randperm(N(t),q(t));
        end
        taskPopulations{t}(rows,:) = child(rows,:);
        raw{t}(rows,:) = NaN;
        [taskObjs{t},raw{t}] = CalcObjs(data,label,taskPopulations{t},indices,t, ...
            balancedData,balancedLabel,raw{t});
        FE = FE + numel(rows);
    end
    
    % 步骤2：基于任务相似度的知识迁移（每5代一次）
    r = 0;
    if FE < FEmax
        [taskPopulations,taskObjs,raw,r] = taskSimilarityBasedTransfer(...
            taskPopulations,taskObjs,raw,data,label,indices,p,balancedData,balancedLabel,FEmax-FE);
        FE = FE + r;
     end
    history.FE(gen+1,1) = FE;
    history.offspring(gen,:) = q;
    history.migrants(gen,1) = r;
    
%     if gen > 1 && mod(gen, 1) == 0
%         % 使用增强型迁移机制
%         [taskPopulations, taskObjs] = directTaskTransfer(...
%             taskPopulations, taskObjs, data, label, indices, rankMIC, gen, maxIt, balancedData, balancedLabel);
%     end
    
     % 步骤3：特征频率感知的子代修复
%     for t = 1:numTasks
%         taskPopulations{t} = featureFrequencyRepair(taskPopulations{t}, rankMIC, gen, maxIt);
%     end
    
    % 步骤4：环境选择（保持各任务种群大小）
    for t = 1:numTasks
        if size(taskPopulations{t},1) > N(t)
            [taskPopulations{t},taskObjs{t},keep] = EnvironmentalSelection(...
                taskPopulations{t},taskObjs{t},N(t));
            raw{t} = raw{t}(keep,:);
            if t == 3
                % 仅刷新当前种群的多样性惩罚，不再训练分类器
                taskObjs{t} = CalcObjs(data,label,taskPopulations{t},indices,t, ...
                    balancedData,balancedLabel,raw{t});
            end
        end
    end
    
    % 步骤5：更新各任务存档
    for t = 1:numTasks
            [taskArchives{1},taskArchiveObjs{1}] = UpdateArchive(...
        taskPopulations{1},taskObjs{1},taskArchives{1},taskArchiveObjs{1},N(1));
    end
    
    % 显示进度
    if mod(gen, 20) == 0
        fprintf('--- 第 %d 代进度报告 ---\n', gen);
        for t = 1:numTasks
            bestError = min(taskObjs{t}(:,1));
            bestAcc = 1 - bestError;
            avgFeatures = mean(taskObjs{t}(:,2));
            fprintf('任务 %d - 最佳精度: %.4f, 平均特征数: %.1f, 种群大小: %d\n', ...
                t, bestAcc, avgFeatures, size(taskPopulations{t}, 1));
        end
    end
end


assert(FE == FEmax && FE == sum(N)+sum(history.offspring(:))+sum(history.migrants));

%% 输出主任务结果
pfs = taskArchives{1};
errTr = taskArchiveObjs{1}(:, 1);
selFeatNum = taskArchiveObjs{1}(:, 2);
solutions = pfs;

fprintf('\n算法完成！找到 %d 个帕累托特征子集\n', size(pfs, 1));

% 显示最终结果
if ~isempty(errTr)
    bestAcc = (1 - min(errTr)) * 100;
    avgFeatures = mean(selFeatNum);
    minFeatures = min(selFeatNum);
    maxFeatures = max(selFeatNum);
    fprintf('最终结果 - 最佳分类精度: %.2f%%, 特征数范围: %d-%d, 平均: %.1f\n', ...
        bestAcc, minFeatures, maxFeatures, avgFeatures);
end
end