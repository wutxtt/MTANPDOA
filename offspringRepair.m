function repairedPop = offspringRepair(population, rankMIC, gen, maxIt)
% 基于特征选择频率的子代修复机制

[popSize, dim] = size(population);
repairedPop = population;
stage = gen / maxIt;

% 计算特征选择频率
featureFreq = sum(population > 0.6) / popSize;

% 动态参数
maxFeatures = max(ceil(dim * (0.4 - 0.2*stage)), 10);
minFeatures = max(ceil(dim * 0.05), 3);

for i = 1:popSize
    individual = population(i, :);
    selectedFeatures = find(individual > 0.6);
    numSelected = length(selectedFeatures);
    
    if numSelected > maxFeatures
        % 基于频率排序，保留高频特征
        featureScores = featureFreq(selectedFeatures);
        [~, freqOrder] = sort(featureScores, 'descend');
        keepFeatures = selectedFeatures(freqOrder(1:maxFeatures));
        
        % 重新构建个体
        repairedIndividual = zeros(1, dim);
        repairedIndividual(keepFeatures) = individual(keepFeatures);
        repairedPop(i, :) = repairedIndividual;
        
    elseif numSelected < minFeatures
        % 基于频率补充低频但重要的特征
        [~, freqOrder] = sort(featureFreq, 'descend');
        candidateFeatures = setdiff(1:dim, selectedFeatures);
        
        if ~isempty(candidateFeatures)
            % 选择MIC值高且频率适中的特征
            candidateScores = rankMIC(candidateFeatures) .* (1 - featureFreq(candidateFeatures));
            [~, scoreOrder] = sort(candidateScores, 'descend');
            
            addNum = minFeatures - numSelected;
            addFeatures = candidateFeatures(scoreOrder(1:min(addNum, length(candidateFeatures))));
            
            repairedIndividual = individual;
            repairedIndividual(addFeatures) = 0.7 + 0.3 * rand(1, length(addFeatures));
            repairedPop(i, :) = repairedIndividual;
        end
    end
end
end