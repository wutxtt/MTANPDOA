function [pop, balancedData, balancedLabel, balancedRankMIC] = initializeBalancedTask(rankMIC, N, data, label, indices)
%% 辅助任务1初始化：平衡化分类
% 输出：pop-种群, balancedData-平衡后的数据, balancedLabel-平衡后的标签
K = max(indices);
balancedData = cell(K,1);
balancedLabel = cell(K,1);
balancedRankMIC = zeros(numel(rankMIC),1);
for f = 1:K
    trainIdx = indices ~= f;
    [balancedData{f}, balancedLabel{f}] = multiClassSMOTE(data(trainIdx,:), label(trainIdx));
    balancedRankMIC = balancedRankMIC + GetMIC(balancedData{f}, balancedLabel{f});
end

% 保留各折训练数据，汇总各折 MIC 后平方归一化
balancedRankMIC = (balancedRankMIC / K).^2;
if sum(balancedRankMIC) == 0
    balancedRankMIC(:) = 1;
end
balancedRankMIC = balancedRankMIC ./ sum(balancedRankMIC);

% 使用平衡数据的特征重要性初始化种群
[pop, ~] = popInitial(balancedRankMIC, N);

fprintf('平衡化任务: 已缓存 %d 个训练折，平衡后各折样本数为 %s\n', K, mat2str(cellfun(@numel,balancedLabel)'));
end

function [balancedData, balancedLabel] = multiClassSMOTE(feat, label, solution)
%% 改进的SMOTE过采样 - 为所有少数类生成样本

if nargin < 3
    solution = ones(1, size(feat, 2)); % 默认使用所有特征
end

% 识别所有类别
uniqueLabels = unique(label);
classCounts = zeros(length(uniqueLabels), 1);
for i = 1:length(uniqueLabels)
    classCounts(i) = sum(label == uniqueLabels(i));
end

% 找到多数类的样本数
majorityCount = max(classCounts);

% 基于特征重要性选择关键特征
importantFeatures = find(solution > 0.5);
if isempty(importantFeatures)
    importantFeatures = 1:size(feat, 2);
end

% 为每个少数类生成样本
allSyntheticData = [];
allSyntheticLabels = [];

for classIdx = 1:length(uniqueLabels)
    currentClass = uniqueLabels(classIdx);
    currentCount = classCounts(classIdx);
    
    % 如果是少数类，需要生成样本
    if currentCount < majorityCount
        numToGenerate = majorityCount - currentCount;
        
        % 获取当前类的数据
        classIdxPos = find(label == currentClass);
        classData = feat(classIdxPos, importantFeatures);
        
        if size(classData, 1) < 2
            % 如果该类只有一个样本，无法进行SMOTE，复制现有样本
            syntheticData = repmat(classData, numToGenerate, 1);
        else
            % 应用SMOTE生成新样本
            syntheticData = zeros(numToGenerate, length(importantFeatures));
            
            for i = 1:numToGenerate
                % 随机选择一个少数类样本
                idx = randi(length(classIdxPos));
                sample = classData(idx, :);
                
                % 找到最近的k个同类样本
%                 k = min(5, length(classIdxPos));
                k = min(5, length(classIdxPos)-1);
                distances = pdist2(sample, classData);
                distances(idx) = Inf; % 排除被抽中的那一行，即使有完全相同的样本
                [~, sortedIdx] = sort(distances);
%                 neighbors = sortedIdx(2:min(k+1, length(classIdxPos))); % 排除自身
                neighbors = sortedIdx(1:k);
                
                if isempty(neighbors)
                    syntheticData(i, :) = sample;
                    continue;
                end
                
                % 随机选择一个邻居
                neighborIdx = neighbors(randi(length(neighbors)));
                neighbor = classData(neighborIdx, :);
                
                % 线性插值生成新样本
                lambda = rand();
                syntheticSample = sample + lambda * (neighbor - sample);
                syntheticData(i, :) = syntheticSample;
            end
        end
        
        % 添加到总合成数据中
        allSyntheticData = [allSyntheticData; syntheticData];
        allSyntheticLabels = [allSyntheticLabels; repmat(currentClass, numToGenerate, 1)];
        
        fprintf('SMOTE: 为类别 %d 生成了 %d 个样本 (原始: %d -> 目标: %d)\n', ...
            currentClass, numToGenerate, currentCount, majorityCount);
    end
end

% 如果没有需要生成的样本，直接返回原始数据
if isempty(allSyntheticData)
    balancedData = feat;
    balancedLabel = label;
    return;
end

% 合并原始数据和所有合成数据
balancedImportantData = [feat(:, importantFeatures); allSyntheticData];
balancedLabel = [label; allSyntheticLabels];

% 重建完整特征数据
balancedData = zeros(size(balancedImportantData, 1), size(feat, 2));
balancedData(:, importantFeatures) = balancedImportantData;

% 对于非重要特征，使用原始数据的均值填充
for i = setdiff(1:size(feat,2), importantFeatures)
    balancedData(:, i) = mean(feat(:, i));
end

% 显示最终平衡结果
finalClassCounts = zeros(length(uniqueLabels), 1);
for i = 1:length(uniqueLabels)
    finalClassCounts(i) = sum(balancedLabel == uniqueLabels(i));
end

fprintf('SMOTE完成: 原始数据 %d 样本 -> 平衡数据 %d 样本\n', size(feat,1), size(balancedData,1));
for i = 1:length(uniqueLabels)
    fprintf('  类别 %d: %d -> %d 样本\n', uniqueLabels(i), classCounts(i), finalClassCounts(i));
end
end
