function [pop, Se] = initializeDiversityTask(rankMIC, N)
%% 辅助任务2初始化：多样性任务

featNum = length(rankMIC);
pop = zeros(N, featNum);

% 增加种群多样性：强制选择不同的特征组合
% numClusters = min(10, ceil(featNum/100)); % 基于特征数动态调整聚类数
% 
% % numClusters = 5;
% % 使用K-means将特征分成不同组
% try
%     if featNum > 100
%         % 对高维数据，使用采样进行聚类
%         sampleSize = min(1000, featNum);
%         sampleIdx = randperm(featNum, sampleSize);
%         [~, featureClusters_temp] = kmeans(rankMIC(sampleIdx)', numClusters);
%         
%         % 扩展到所有特征
%         featureClusters = zeros(featNum, 1);
%         for i = 1:numClusters
%             clusterCenter = mean(rankMIC(sampleIdx(featureClusters_temp == i)));
%             distances = abs(rankMIC - clusterCenter);
%             featureClusters(distances == min(distances)) = i;
%         end
%         % 处理未分配的特征
%         unassigned = featureClusters == 0;
%         featureClusters(unassigned) = mod(find(unassigned), numClusters) + 1;
%     else
%         [~, featureClusters] = kmeans(rankMIC', numClusters);
%     end
% catch
%     featureClusters = mod(1:featNum, numClusters) + 1;
% end
% 
% % 确保每个聚类至少有一个特征
% clusterCounts = histcounts(featureClusters, 1:numClusters+1);
% emptyClusters = find(clusterCounts == 0);
% if ~isempty(emptyClusters)
%     for i = 1:length(emptyClusters)
%         featureClusters(randi(featNum)) = emptyClusters(i);
%     end

numClusters = min(10,numel(unique(rankMIC)));
if numClusters == 1
    featureClusters = ones(featNum,1);
else
    featureClusters = kmeans(rankMIC(:),numClusters,'MaxIter',1000);
end

for i = 1:N
    % 从每个聚类中选择不同数量的特征
    selectedFeatures = [];
    
    for cluster = 1:numClusters
        clusterFeatures = find(featureClusters == cluster);
        if isempty(clusterFeatures)
            continue;
        end
        
        % 每个聚类选择1-3个特征，基于聚类大小调整
        maxSelect = min(3, max(1, floor(length(clusterFeatures) * 0.3)));
        numSelectFromCluster = randi([1, maxSelect]);
%         selectedFromCluster = randsample(clusterFeatures, numSelectFromCluster);
%         selectedFeatures = [selectedFeatures, selectedFromCluster];
        selectedFromCluster = clusterFeatures(randperm(numel(clusterFeatures),numSelectFromCluster));
        selectedFeatures = [selectedFeatures, selectedFromCluster(:)'];
    end
    
    % 创建新的个体
    if ~isempty(selectedFeatures)
        newIndividual = zeros(1, featNum);
        newIndividual(selectedFeatures) = 0.5 + 0.5 * rand(1, length(selectedFeatures));
        pop(i, :) = newIndividual;
    else
        % 回退到基于MIC的初始化
        [pop(i, :), ~] = popInitial(rankMIC, 1);
    end
end

Se = featNum;
fprintf('多样性任务: 使用 %d 个特征聚类初始化，确保特征组合多样性\n', numClusters);
end
