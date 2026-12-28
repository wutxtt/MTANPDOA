function repairedPop = featureFrequencyRepair(population, rankMIC, gen, maxIt)
%% 特征频率感知的子代修复机制

[popSize, dim] = size(population);
repairedPop = population;
stage = gen / maxIt;

% 计算特征选择频率
featureFreq = sum(population > 0.6) / popSize;

% 动态参数（基于特征频率）
maxFeatures = max(ceil(dim * (0.4 - 0.2*stage)), 8);
minFeatures = max(ceil(dim * 0.05), 3);

% 特征重要性权重（结合MIC和频率）
featureImportance = rankMIC' .* (1 - featureFreq); % 低频高MIC特征更重要

for i = 1:popSize
    individual = population(i, :);
    selectedFeatures = find(individual > 0.6);
    numSelected = length(selectedFeatures);
    
    if numSelected > maxFeatures
        % 基于特征重要性排序，保留重要特征
        importanceScores = featureImportance(selectedFeatures);
        [~, importanceOrder] = sort(importanceScores, 'descend');
        keepFeatures = selectedFeatures(importanceOrder(1:maxFeatures));
        
        % 重新构建个体
        repairedIndividual = zeros(1, dim);
        repairedIndividual(keepFeatures) = individual(keepFeatures);
        repairedPop(i, :) = repairedIndividual;
        
    elseif numSelected < minFeatures
        % 基于特征重要性补充特征
        [~, importanceOrder] = sort(featureImportance, 'descend');
        candidateFeatures = setdiff(1:dim, selectedFeatures);
        
        if ~isempty(candidateFeatures)
            % 选择重要性高且频率适中的特征
            candidateScores = featureImportance(candidateFeatures);
            [~, scoreOrder] = sort(candidateScores, 'descend');
            
            addNum = minFeatures - numSelected;
            addFeatures = candidateFeatures(scoreOrder(1:min(addNum, length(candidateFeatures))));
            
            repairedIndividual = individual;
            repairedIndividual(addFeatures) = 0.7 + 0.3 * rand(1, length(addFeatures));
            repairedPop(i, :) = repairedIndividual;
        end
    end
    
    % 额外处理：对于低频重要特征，给予激活机会
    if rand() < 0.1 % 10%概率
        lowFreqImportant = find(featureImportance > quantile(featureImportance, 0.7) & ...
                               featureFreq < 0.2 & ...
                               individual <= 0.6);
        if ~isempty(lowFreqImportant)
            activateNum = min(2, length(lowFreqImportant));
            activateFeatures = lowFreqImportant(randperm(length(lowFreqImportant), activateNum));
            repairedPop(i, activateFeatures) = 0.5 + 0.3 * rand(1, activateNum);
        end
    end
end

% 显示特征频率统计
if mod(gen, 10) == 0
    activeFeatureRatio = mean(featureFreq > 0);
    highFreqFeatures = sum(featureFreq > 0.5);
    fprintf('特征频率统计: 活跃特征比例: %.3f, 高频特征数: %d\n', ...
        activeFeatureRatio, highFreqFeatures);
end
end